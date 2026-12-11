//! Tests for cards filed in `src/eoe.rs`, in card order.

use crate::support::{
    game::{five_color_unfunded_setup, move_card, pin_top, set_counters, until_end_of_turn},
    inspect::{card_of, counters_of, has_action, offered_cards, tapped, top_activation},
    play::{activate, fork_selecting, move_and_settle, select_card, settle},
};
use managym::state::ability::DamageKind;
use managym::{
    agent::{action::Action, observation::Observation},
    flow::turn::StepKind,
    state::{
        card::Keyword,
        effect::Modification,
        game_object::PlayerId,
        mana::ManaCost,
        payment::{How, Toward},
        permanent::CounterKind,
        player::{ManaFloats, ManaPayment},
        zone::ZoneType,
    },
};

/// Station (CR 702.184a) taps one other untapped creature, whatever its
/// power and under either payment setting, and puts charge counters equal to
/// that creature's power on the Spacecraft as the ability resolves. The
/// receipt names the creature; each choice is its own line of play.
#[test]
fn lumen_class_frigate_stations_for_the_tapped_creatures_power() {
    for auto in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Lumen-Class Frigate",
            "Gray Ogre",
            "Hill Giant",
            "Wall of Stone",
        ]);
        let frigate = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
        until_end_of_turn(&mut s, wall, Modification::pump(-1, 0));
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        // Summoning-sick creatures can station: it is not a {T} cost.
        activate(&mut s, frigate, 0);
        let creatures = [(ogre, 2), (giant, 3), (wall, 0)];
        let mut offered = offered_cards(&s);
        offered.sort();
        let mut expected: Vec<_> = creatures.iter().map(|(id, _)| card_of(&s, *id)).collect();
        expected.sort();
        assert_eq!(offered, expected, "auto={auto}");
        let frame = s.game().semantic_decision_frame().unwrap();
        assert!(
            frame
                .offers
                .iter()
                .any(|offer| offer.label == "Tap Hill Giant to station"),
            "{:?}",
            frame.offers
        );

        let context = s.game().decision_context(PlayerId(0)).unwrap();
        assert!(
            context.instruction.contains("to station"),
            "{}",
            context.instruction
        );

        // A fork at the tap choice: the counters follow the creature chosen.
        for (creature, power) in creatures {
            let chosen = card_of(&s, creature);
            let mut fork = fork_selecting(&s, chosen);
            let ability = top_activation(&fork);
            assert_eq!(
                ability
                    .paid
                    .contributed(How::Tapped, Toward::Station)
                    .collect::<Vec<_>>(),
                [chosen]
            );
            for viewer in [PlayerId(0), PlayerId(1)] {
                let obs = Observation::for_player(fork.game(), viewer);
                assert_eq!(obs.stack_objects[0].paid_amount, Some(power));
            }
            let context = fork.game().decision_context(PlayerId(0)).unwrap();
            assert!(
                context
                    .pending
                    .iter()
                    .any(|line| line.starts_with("Paid with: tapped ")
                        && line.ends_with(" to station.")),
                "{:?}",
                context.pending
            );
            settle(&mut fork);
            assert_eq!(
                counters_of(&fork, frigate, CounterKind::Charge),
                power,
                "auto={auto}"
            );
            assert!(tapped(&fork, creature));
        }

        let giant_object = card_of(&s, giant);
        select_card(&mut s, giant_object);
        settle(&mut s);
        assert_eq!(counters_of(&s, frigate, CounterKind::Charge), 3);
        assert!(tapped(&s, giant) && !tapped(&s, ogre) && !tapped(&s, frigate));
    }
}

/// A creature that left the battlefield before the station ability resolves
/// counts for its last known power.
#[test]
fn lumen_class_frigate_stations_for_a_departed_creatures_last_known_power() {
    let mut s = five_color_unfunded_setup(&["Lumen-Class Frigate", "Hill Giant"]);
    let frigate = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_object = card_of(&s, giant);
    activate(&mut s, frigate, 0);
    if s.game().state.stack_objects.is_empty() {
        select_card(&mut s, giant_object);
    }
    // The tap identifies the creature. Its power can still change in response.
    until_end_of_turn(&mut s, giant, Modification::pump(2, 0));
    move_card(&mut s, giant_object, ZoneType::Graveyard);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = Observation::for_player(s.game(), viewer);
        assert_eq!(obs.stack_objects[0].paid_amount, Some(5));
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, frigate, CounterKind::Charge), 5);
}

/// The printed levels read the charge counters: other creatures get +1/+1 at
/// two, and at twelve the Frigate is a 3/5 artifact creature with flying and
/// lifelink that still stations, never by tapping itself. Station only as a
/// sorcery.
#[test]
fn lumen_class_frigate_levels_follow_its_charge_counters() {
    let mut s = five_color_unfunded_setup(&["Lumen-Class Frigate", "Gray Ogre", "Hill Giant"]);
    let frigate = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let stations = |a: &Action| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == frigate);

    for (charge, ogre_power, creature) in
        [(1, 2, false), (2, 3, false), (11, 3, false), (12, 3, true)]
    {
        set_counters(&mut s, frigate, CounterKind::Charge, charge);
        let view = s.game().characteristics(frigate);
        assert_eq!(view.is_creature(), creature, "charge={charge}");
        assert_eq!(view.keywords.has(Keyword::Flying), creature);
        assert_eq!(view.keywords.has(Keyword::Lifelink), creature);
        assert_eq!(s.game().characteristics(ogre).power, ogre_power);
        assert_eq!(s.game().characteristics(foe).power, 2);
    }
    let view = s.game().characteristics(frigate);
    assert_eq!((view.power, view.toughness), (3, 5));

    // A creature Frigate is not "another creature": only the Ogre is offered.
    activate(&mut s, frigate, 0);
    assert_eq!(offered_cards(&s), [card_of(&s, ogre)]);
    let ogre_object = card_of(&s, ogre);
    select_card(&mut s, ogre_object);
    settle(&mut s);
    // The Ogre is 3/3 under the Frigate's own bonus as the ability resolves.
    assert_eq!(counters_of(&s, frigate, CounterKind::Charge), 15);

    // With every other creature tapped there is nothing to station with.
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, stations));
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(has_action(&s, stations));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!has_action(&s, stations), "station only as a sorcery");
}

#[test]
fn silencer_and_fynn_count_artifact_creature_hits() {
    use crate::support::{
        game::{clear_summoning_sickness, until_end_of_turn},
        play::{attack_with, pass_until, resolve_top},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keywords, effect::Modification},
    };

    for token in [false, true] {
        let mut s = five_color_unfunded_setup(&["Virulent Silencer", "Fynn, the Fangbearer"]);
        let fynn = s.force_permanent_on_battlefield(0, "Fynn, the Fangbearer");
        let silencer = s.force_permanent_on_battlefield(0, "Virulent Silencer");
        let attacker = if token {
            s.game_mut()
                .create_token("token.ballistic_boulder", PlayerId(0))
                .unwrap()
        } else {
            silencer
        };
        clear_summoning_sickness(&mut s, attacker);
        until_end_of_turn(
            &mut s,
            attacker,
            Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
        );
        s.game_mut().state.players[1]
            .counters
            .change(CounterKind::Poison, 6);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, attacker);
        let triggers = if token { 1 } else { 2 };
        s.advance_until(
            |s| {
                s.game().state.stack_objects.len() == triggers
                    && s.action_space().kind == ActionSpaceKind::Priority
            },
            "missing poison trigger".into(),
        );
        let source = card_of(&s, fynn);
        s.game_mut().move_object(source, ZoneType::Exile);
        resolve_top(&mut s);
        assert_eq!(
            s.game().state.players[1].counters.get(CounterKind::Poison),
            8
        );
        if !token {
            resolve_top(&mut s);
        }
        s.assert_life(1, 18);
        assert_eq!(
            s.game().state.players[1].counters.get(CounterKind::Poison),
            if token { 8 } else { 10 }
        );
        assert_eq!(s.game().winner_index(), (!token).then_some(0));
    }
}

#[test]
fn silencer_requires_combat_damage_to_the_player() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, cast_card, pass_until, settle_targeting_opponent},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            ability::Actor,
            card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect},
        },
    };

    for prevent in [false, true] {
        let mut s = five_color_unfunded_setup(&["Virulent Silencer", "Gray Ogre"]);
        let attacker = s.force_permanent_on_battlefield(0, "Virulent Silencer");
        clear_summoning_sickness(&mut s, attacker);
        let defender = s.force_permanent_on_battlefield(1, "Gray Ogre");
        if prevent {
            let object = card_of(&s, defender);
            s.game_mut().state[object].replacement_effects =
                vec![ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(),
                    recipient: DamageRecipient::player_or_their_permanents(Actor::You),
                    kind: DamageKind::Any,
                    transform: DamageTransform::Prevent(2),
                }];
        }
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        if prevent {
            s.decline_block();
        } else {
            s.declare_block();
        }
        s.advance_to_step(StepKind::EndOfCombat);
        s.assert_life(1, 20);
        assert_eq!(
            s.game().state.players[1].counters.get(CounterKind::Poison),
            0
        );
    }

    let mut s = five_color_unfunded_setup(&["Virulent Silencer", "Warstorm Surge"]);
    s.force_permanent_on_battlefield(0, "Warstorm Surge");
    let silencer = crate::support::game::force_new_card_in_hand(&mut s, 0, "Virulent Silencer");
    s.set_player_mana_pool(0, "3");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast_card(&mut s, silencer);
    settle_targeting_opponent(&mut s);
    s.assert_life(1, 18);
    assert_eq!(
        s.game().state.players[1].counters.get(CounterKind::Poison),
        0
    );
}

#[test]
fn dominion_bracelet_exiles_the_chosen_grantor_at_the_equipped_price() {
    use crate::support::inspect::zone_of;
    use managym::state::target::Target;
    for selected in 0..2 {
        let mut s = five_color_unfunded_setup(&[
            "The Dominion Bracelet",
            "Sakashima of a Thousand Faces",
            "Gray Ogre",
        ]);
        s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let bracelets = [0, 1].map(|copy| {
            let bracelet = s.force_permanent_on_battlefield(0, "The Dominion Bracelet");
            s.set_player_mana_pool(0, "1");
            activate(&mut s, bracelet, 0);
            assert!(s.choose_target(Target::Permanent(ogre)));
            settle(&mut s);
            if copy == 0 {
                let equipped = s.game().characteristics(ogre);
                assert_eq!(equipped.power, 3);
                assert_eq!(equipped.activated_abilities[0].mana_cost.generic(), 12);
            }
            card_of(&s, bracelet)
        });
        let view = s.game().characteristics(ogre);
        assert_eq!(view.power, 4);
        let index = view
            .activated_abilities
            .iter()
            .position(|a| {
                a.acquired
                    .and_then(|grant| grant.attachment)
                    .is_some_and(|g| g.grantor == bracelets[selected])
            })
            .unwrap();
        assert_eq!(view.activated_abilities[index].mana_cost.generic(), 11);
        for (counters, price) in [(12, 0), (11, 0), (10, 1)] {
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, counters);
            assert_eq!(
                s.game().characteristics(ogre).activated_abilities[index]
                    .mana_cost
                    .generic(),
                price
            );
        }
        use managym::state::mana::{Mana, ManaRestriction};
        let restriction = ManaRestriction::ExceptNonartifactSpells;
        s.set_player_mana_pool(0, "U");
        s.game_mut().state.players[0].mana_pool.add(
            &Mana::restricted_to(restriction.clone(), [0, 0, 0, 0, 0, 1]),
            None,
        );
        if selected == 1 {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        let obs = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
        use managym::agent::{
            observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
        };
        let config = ObservationEncoderConfig::default();
        let encoded = InputRows::read(&obs, &config).unwrap();
        let frame = s.game().semantic_decision_frame().unwrap();
        for bracelet in bracelets {
            let grantor = s.game().state.permanent_of(bracelet).unwrap();
            let expected = format!(
                "exile The Dominion Bracelet (permanent {})",
                s.game().state.permanents[grantor].as_ref().unwrap().id.0
            );
            let action_index = obs
                .action_space
                .actions
                .iter()
                .position(|a| {
                    a.description
                        .as_ref()
                        .is_some_and(|d| d.contains(&expected))
                })
                .unwrap();
            let offer = &obs.action_space.actions[action_index];
            let label = &frame.offers[action_index].label;
            assert!(label.starts_with("Activate ability of Gray Ogre:"));
            assert!(label.contains(&expected));
            for (slot, id) in offer.focus.iter().enumerate() {
                let row = obs
                    .agent_permanents
                    .iter()
                    .position(|p| p.id == *id)
                    .unwrap();
                assert_eq!(
                    encoded.row("action_focus", action_index)[slot] as usize,
                    2 + 2 * config.layout.limits.cards_per_player + row
                );
            }
            assert_eq!(
                offer.focus,
                [ogre, grantor]
                    .map(|id| s.game().state.permanents[id].as_ref().unwrap().id.0 as i32)
            );
        }
        let action_index = s.action_space().actions.iter().position(|action| matches!(action,
            Action::ActivateAbility { permanent, ability_index, .. } if *permanent == ogre && *ability_index == index)).unwrap();
        let mut indexed = crate::support::play::fork_stepping(&s, action_index);
        let command = managym::decision::Command {
            command_id: format!("bracelet-{selected}"),
            expected_revision: frame.revision,
            offer_id: frame.offers[action_index].id.0,
            object_preconditions: vec![],
        };
        s.game_mut().execute_semantic_command(&command).unwrap();
        assert!(indexed.choose_target(Target::Player(PlayerId(1))));
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        if selected == 0 {
            let root = s.game().state.deterministic_hash();
            let choices = s.action_space().actions.len();
            assert_eq!(choices, 2, "{:?}", s.action_space());
            let mut colors = Vec::new();
            for choice in 0..choices {
                let fork = crate::support::play::fork_stepping(&s, choice);
                let replay = crate::support::play::fork_stepping(&s, choice);
                let paid = &top_activation(&fork).paid;
                assert_eq!(paid, &top_activation(&replay).paid);
                assert_eq!(
                    fork.game().state.deterministic_hash(),
                    replay.game().state.deterministic_hash()
                );
                assert_eq!(
                    paid.contributed(How::Exiled, Toward::Printed)
                        .collect::<Vec<_>>(),
                    [bracelets[selected]]
                );
                let color = paid.mana()[0].color;
                colors.push(color);
                let pool = &fork.game().state.players[0].mana_pool;
                assert_eq!(pool.total(), 1);
                assert_eq!(
                    pool.mana().restricted_of(&restriction)[5],
                    u8::from(color != 5)
                );
            }
            colors.sort();
            assert_eq!(colors, [1, 5]);
            assert_eq!(s.game().state.deterministic_hash(), root);
            s.step_action(0);
            indexed.step_action(0);
        } else {
            assert_eq!(top_activation(&s).paid.mana()[0].color, 5);
        }
        let ability = top_activation(&s);
        assert_eq!(ability.paid, top_activation(&indexed).paid);
        assert_eq!(
            s.game().state.players[0].mana_pool,
            indexed.game().state.players[0].mana_pool
        );
        for bracelet in bracelets {
            assert_eq!(zone_of(&s, bracelet), zone_of(&indexed, bracelet));
        }
        assert_eq!(
            ability
                .paid
                .contributed(How::Exiled, Toward::Printed)
                .collect::<Vec<_>>(),
            [bracelets[selected]]
        );
        assert_eq!(zone_of(&s, bracelets[selected]), Some(ZoneType::Exile));
        assert_eq!(
            zone_of(&s, bracelets[1 - selected]),
            Some(ZoneType::Battlefield)
        );
        assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
        if selected == 1 {
            crate::support::play::counter_stacked_ability(&mut s);
        } else {
            settle(&mut s);
        }
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(
            s.game().decision_controller(PlayerId(1)),
            PlayerId(selected)
        );
    }
}

/// Unravel draws only if the countered spell's payment was below its mana
/// value, including the announced X (CR 202.3e and 608.2h).
#[test]
fn unravel_draws_when_the_countered_spell_cost_less_than_its_mana_value() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, plant_in_graveyard},
        inspect::{top_spell, zone_of},
        play::{cast_card, choose_mode},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};
    for (name, discount, x, spent, draws) in [
        ("Tolarian Terror", true, None, 3, true),
        ("Tolarian Terror", false, None, 7, false),
        ("Exsanguinate", true, Some(2), 3, true),
        ("Exsanguinate", false, Some(2), 4, false),
    ] {
        let mut s = five_color_setup(&[
            "Unravel",
            "Tolarian Terror",
            "Consider",
            "Exsanguinate",
            "The Darkness Crystal",
        ]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        match (name, discount) {
            ("Tolarian Terror", true) => {
                for _ in 0..4 {
                    plant_in_graveyard(&mut s, 0, "Consider");
                }
            }
            ("Exsanguinate", true) => {
                s.force_permanent_on_battlefield(0, "The Darkness Crystal");
            }
            _ => {}
        }
        let card = force_new_card_in_hand(&mut s, 0, name);
        cast_card(&mut s, card);
        if let Some(x) = x {
            choose_mode(&mut s, x);
        }
        let spell = top_spell(&s).object;
        assert_eq!(top_spell(&s).spent.total(), spent);
        s.pass_priority();
        let unravel = force_new_card_in_hand(&mut s, 1, "Unravel");
        let hand = s.zone_size(1, ZoneType::Hand);
        cast_card(&mut s, unravel);
        assert!(s.choose_target(Target::StackSpell(spell)));
        settle(&mut s);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        assert_eq!(
            s.zone_size(1, ZoneType::Hand),
            hand - 1 + usize::from(draws),
            "{name}, discount {discount}"
        );
    }
}

/// Plasma Bolt deals 3 instead of 2 once a nonland permanent left the
/// battlefield this turn, whoever controlled it, or once any player warped
/// a spell; a departing land is not enough.
#[test]
fn void_plasma_bolt_reads_any_players_nonland_departure_or_committed_warp() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, move_card},
        play::{cast_card, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };
    let bolt = |s: &mut crate::support::game::Scenario| {
        let life = s.life(1);
        s.set_player_mana_pool(0, "R");
        let card = force_new_card_in_hand(s, 0, "Plasma Bolt");
        cast_card(s, card);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(s);
        life - s.life(1)
    };
    let mut s = five_color_setup(&["Plasma Bolt", "Gray Ogre"]);
    assert_eq!(bolt(&mut s), 2, "nothing left");
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let land = s.game().state.permanents[land].as_ref().unwrap().object;
    move_card(&mut s, land, ZoneType::Graveyard);
    assert_eq!(bolt(&mut s), 2, "a land left");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = s.game().state.permanents[ogre].as_ref().unwrap().object;
    move_card(&mut s, ogre, ZoneType::Graveyard);
    assert_eq!(bolt(&mut s), 3, "the opponent's creature left");

    let mut s = five_color_setup(&["Plasma Bolt", "Bygone Colossus", "High Fae Trickster"]);
    s.force_permanent_on_battlefield(1, "High Fae Trickster");
    let card = force_new_card_in_hand(&mut s, 1, "Bygone Colossus");
    s.pass_priority();
    cast_printed_warp(&mut s, card);
    settle(&mut s);
    assert_eq!(bolt(&mut s), 3, "the opponent warped");
}

/// CR 702.184c. Use higher toughness at resolution, with live or last
/// known characteristics of the station contribution.
#[test]
fn cr_702_184c_tapestry_warden_stations_using_higher_toughness() {
    for (creature_leaves, warden_leaves, expected) in
        [(false, false, 8), (true, false, 8), (false, true, 0)]
    {
        let mut s =
            five_color_unfunded_setup(&["Tapestry Warden", "Lumen-Class Frigate", "Wall of Stone"]);
        let warden = s.force_permanent_on_battlefield(0, "Tapestry Warden");
        let frigate = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
        let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
        let wall_object = card_of(&s, wall);

        activate(&mut s, frigate, 0);
        select_card(&mut s, wall_object);
        assert_eq!(
            Observation::for_player(s.game(), PlayerId(0)).stack_objects[0].paid_amount,
            Some(8)
        );
        if creature_leaves {
            move_card(&mut s, wall_object, ZoneType::Graveyard);
        }
        if warden_leaves {
            let object = card_of(&s, warden);
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(s.game(), viewer);
            assert_eq!(obs.stack_objects[0].paid_amount, Some(expected));
        }
        settle(&mut s);
        assert_eq!(counters_of(&s, frigate, CounterKind::Charge), expected);
    }
}

#[test]
fn tapestry_warden_assigns_higher_toughness_in_combat_for_attackers_and_blockers() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::zone_of,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&["Tapestry Warden", "Hill Giant", "Wall of Stone"]);
    let warden = s.force_permanent_on_battlefield(0, "Tapestry Warden");
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_object = card_of(&s, giant);
    clear_summoning_sickness(&mut s, warden);
    assert_eq!(s.game().characteristics(warden).pt(), (3, 4));

    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, warden);
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(s.life(1), 16);

    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, giant);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        let block = s.action_space().actions.iter().position(|action| {
            matches!(action, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == wall)
        });
        match block {
            Some(index) => s.step_action(index),
            None => s.decline_block(),
        }
    }
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(zone_of(&s, giant_object), Some(ZoneType::Graveyard));
    assert_eq!(s.game().characteristics(wall).pt(), (0, 8));
}

#[test]
fn tapestry_warden_does_not_replace_power_for_fling() {
    use crate::support::{
        inspect::zone_of,
        play::{cast, target_opponent},
    };
    use managym::state::zone::ZoneType;

    let mut s =
        five_color_unfunded_setup(&["Tapestry Warden", "Fling", "Giant Spider", "Wall of Stone"]);
    s.force_permanent_on_battlefield(0, "Tapestry Warden");
    let spider = s.force_permanent_on_battlefield(0, "Giant Spider");
    let card = card_of(&s, spider);
    s.force_permanent_on_battlefield(0, "Wall of Stone");
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Fling");
    target_opponent(&mut s);
    select_card(&mut s, card);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    s.assert_life(1, 18);
}

fn cast_printed_warp(
    s: &mut crate::support::game::Scenario,
    card: managym::state::game_object::ObjectId,
) {
    use crate::support::play::{command, pay_rest};
    use managym::flow::cast_permission::PlayRoute;

    s.game_mut().scenario_refresh_priority().unwrap();
    command(s, |a| {
        matches!(a, Action::CastSpell {
        object, route: Some(PlayRoute::SelfCard(_)), ..
    } if *object == card)
    });
    pay_rest(s);
}

#[test]
fn warp_colossus_returns_from_its_exact_exile_appearance_on_a_later_turn() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, top_spell},
        play::{cast_card, castable},
    };
    use managym::state::permission::PlayKeyword;

    for warp in [true, false] {
        let mut s = five_color_unfunded_setup(&["Bygone Colossus", "High Fae Trickster"]);
        s.force_permanent_on_battlefield(0, "High Fae Trickster");
        s.force_permanent_on_battlefield(1, "High Fae Trickster");
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.set_player_mana_pool(0, "9");
        let card = force_new_card_in_hand(&mut s, 0, "Bygone Colossus");
        let unrelated = force_new_card_in_hand(&mut s, 0, "Bygone Colossus");
        let unrelated = move_card(&mut s, unrelated, ZoneType::Exile);
        s.game_mut().skip_trivial = true;
        assert!(castable(&mut s, card));
        let frame = s.game().semantic_decision_frame().unwrap();
        let cast_offers: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .zip(&frame.offers)
            .filter(
                |(action, _)| matches!(action, Action::CastSpell { object, .. } if *object == card),
            )
            .collect();
        assert_eq!(cast_offers.len(), 2);
        assert!(cast_offers
            .iter()
            .any(|(_, offer)| offer.label.contains("with warp for {3}")));
        s.game_mut().skip_trivial = false;
        if warp {
            s.assert_exact_restore(|s| cast_printed_warp(s, card));
        } else {
            cast_card(&mut s, card);
        }
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), if warp { 3 } else { 9 });
        assert_eq!(spell.spent.was_cast_with(PlayKeyword::Warp), warp);
        let stack_object = spell.object;
        settle(&mut s);
        let entered = s.game().state.zones.successor(stack_object).unwrap();
        assert_eq!(
            s.game().state.zones.zone_of(entered),
            Some(ZoneType::Battlefield)
        );
        s.assert_exact_restore(|s| {
            s.advance_to_step(StepKind::End);
            settle(s);
        });
        if !warp {
            assert_eq!(
                s.game().state.zones.zone_of(entered),
                Some(ZoneType::Battlefield)
            );
            continue;
        }
        let exiled = s.game().state.zones.successor(entered).unwrap();
        assert_eq!(s.game().state.zones.zone_of(exiled), Some(ZoneType::Exile));
        let exiled_turn = s.game().state.turn.turn_number;
        for viewer in [PlayerId(0), PlayerId(1)] {
            let observation = Observation::for_player(s.game(), viewer);
            let row = observation
                .agent_cards
                .iter()
                .chain(&observation.opponent_cards)
                .find(|row| row.id == s.game().state[exiled].id.0 as i32)
                .unwrap();
            assert!(!row.face_down);
            assert_eq!(row.cast_permissions.len(), 1);
            assert_eq!(row.cast_permissions[0].after_turn, Some(exiled_turn));
        }
        s.set_player_mana_pool(0, "9");
        assert!(
            !castable(&mut s, exiled),
            "flash does not bypass the turn gate"
        );
        s.advance_to_active_step(1, StepKind::Main);
        s.set_player_mana_pool(1, "9");
        assert!(!castable(&mut s, exiled), "the opponent has no permission");
        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "9");
        assert!(castable(&mut s, exiled));
        assert!(!can_cast(&s, unrelated));
        cast_card(&mut s, exiled);
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), 9);
        assert!(!spell.spent.was_cast_with(PlayKeyword::Warp));
        let stack_object = spell.object;
        settle(&mut s);
        let entered = s.game().state.zones.successor(stack_object).unwrap();
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(
            s.game().state.zones.zone_of(entered),
            Some(ZoneType::Battlefield)
        );
    }
}

#[test]
fn warp_delayed_exile_ignores_reentered_and_phased_out_permanents() {
    use crate::support::{game::force_new_card_in_hand, inspect::top_spell, play::castable};

    for disposition in ["exiled", "blinked", "phased out"] {
        let mut s = five_color_unfunded_setup(&["Bygone Colossus"]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.set_player_mana_pool(0, "3");
        let hand = force_new_card_in_hand(&mut s, 0, "Bygone Colossus");
        cast_printed_warp(&mut s, hand);
        let spell = top_spell(&s).object;
        settle(&mut s);
        let entered = s.game().state.zones.successor(spell).unwrap();
        let (appearance, zone) = match disposition {
            "phased out" => {
                let phased = s.game().lookup_current_permanent(entered).unwrap();
                s.game_mut().phase_out([phased]);
                (entered, ZoneType::Battlefield)
            }
            "blinked" => {
                let exiled = move_card(&mut s, entered, ZoneType::Exile);
                (
                    move_card(&mut s, exiled, ZoneType::Battlefield),
                    ZoneType::Battlefield,
                )
            }
            _ => (move_card(&mut s, entered, ZoneType::Exile), ZoneType::Exile),
        };
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(s.game().state.zones.zone_of(appearance), Some(zone));
        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "9");
        assert!(!castable(&mut s, appearance));
    }
}

#[test]
fn warp_countered_spell_still_counts_but_creates_no_delayed_exile() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{top_spell, zone_of},
        play::cast_card,
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Bygone Colossus", "Unravel"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let hand = force_new_card_in_hand(&mut s, 0, "Bygone Colossus");
    cast_printed_warp(&mut s, hand);
    let spell = top_spell(&s).object;
    s.pass_priority();
    let unravel = force_new_card_in_hand(&mut s, 1, "Unravel");
    cast_card(&mut s, unravel);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);

    assert!(s.game().state.turn.history[0].warped_this_turn);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert!(s.game().state.delayed_triggers.is_empty());
}

#[test]
fn timeline_culler_warps_from_graveyard_for_mana_and_life() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, castable},
    };
    use managym::state::permission::PlayKeyword;

    let mut s = five_color_unfunded_setup(&["Timeline Culler"]);
    let hand = force_new_card_in_hand(&mut s, 0, "Timeline Culler");
    let grave = move_card(&mut s, hand, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "BB");
    s.game_mut().scenario_set_life(PlayerId(0), 1);
    assert!(
        !castable(&mut s, grave),
        "normal mana cannot pay for a graveyard cast"
    );
    s.game_mut().scenario_set_life(PlayerId(0), 20);
    assert!(castable(&mut s, grave));
    let frame = s.game().semantic_decision_frame().unwrap();
    let labels: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .zip(&frame.offers)
        .filter_map(|(action, offer)| {
            matches!(action, Action::CastSpell { object, .. } if *object == grave)
                .then_some(offer.label.as_str())
        })
        .collect();
    assert_eq!(labels.len(), 1);
    assert!(labels[0].contains("with warp for {B}, 2 life"));
    s.assert_exact_restore(|s| {
        crate::support::play::command(
            s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == grave),
        );
        crate::support::play::pay_rest(s);
    });
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(spell.spent.life(), 2);
    assert!(spell.spent.was_cast_with(PlayKeyword::Warp));
    let stack = spell.object;
    s.assert_life(0, 18);
    settle(&mut s);
    let entered = s.game().state.zones.successor(stack).unwrap();
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    let exiled = s.game().state.zones.successor(entered).unwrap();
    assert_eq!(s.game().state.zones.zone_of(exiled), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "BB");
    cast_card(&mut s, exiled);
    crate::support::play::pay_rest(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 2);
    assert_eq!(spell.spent.life(), 0);
    assert!(!spell.spent.was_cast_with(PlayKeyword::Warp));
}

// XMage's TannukSteadfastSecondTest uses Clive for the transforming cases
// and Toralf for the modal case. Gwen supplies the modal front in our catalog.
#[test]
fn tannuk_granted_warp_tracks_double_faced_casts_and_exact_returns() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{now, permanent_of, top_spell},
        play::{cast_card, command, pay_rest},
    };
    use managym::{flow::cast_permission::PlayRoute, state::permission::PlayKeyword};

    for (front, transform, normal_mana) in [
        ("Clive, Ifrit's Dominant", false, "4RR"),
        ("Clive, Ifrit's Dominant", true, "4RR"),
        ("Afflicted Deserter", false, "3R"),
        ("Gwen Stacy", false, "1R"),
    ] {
        let mut s = five_color_unfunded_setup(&["Tannuk, Steadfast Second", front]);
        s.force_permanent_on_battlefield(0, "Tannuk, Steadfast Second");
        let hand = force_new_card_in_hand(&mut s, 0, front);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.set_player_mana_pool(0, "2R");
        s.game_mut().scenario_refresh_priority().unwrap();
        command(&mut s, |action| {
            matches!(action, Action::CastSpell {
                object, profile, route: Some(PlayRoute::Static { .. }), ..
            } if *object == hand && profile.is_front())
        });
        let spell = top_spell(&s);
        assert!(spell.profile.is_front());
        assert!(spell.spent.was_cast_with(PlayKeyword::Warp));
        let stacked = spell.object;
        settle(&mut s);
        let entered = s.game().state.zones.successor(stacked).unwrap();
        assert_eq!(s.game().state[entered].name, front);

        if transform {
            s.set_player_mana_pool(0, "4RR");
            let permanent = permanent_of(&s, entered).unwrap();
            activate(&mut s, permanent, 0);
            pay_rest(&mut s);
            settle(&mut s);
            let returned = now(&s, entered);
            assert_ne!(returned, entered);
            assert_eq!(s.game().state[returned].name, "Ifrit, Warden of Inferno");
            s.advance_to_step(StepKind::End);
            settle(&mut s);
            assert_eq!(
                s.game().state.zones.zone_of(returned),
                Some(ZoneType::Battlefield)
            );
        } else {
            s.advance_to_step(StepKind::End);
            settle(&mut s);
            let exiled = s.game().state.zones.successor(entered).unwrap();
            assert_eq!(s.game().state.zones.zone_of(exiled), Some(ZoneType::Exile));
            s.advance_to_active_step(0, StepKind::Main);
            s.set_player_mana_pool(0, normal_mana);
            cast_card(&mut s, exiled);
            let spell = top_spell(&s);
            assert!(spell.profile.is_front());
            assert!(!spell.spent.was_cast_with(PlayKeyword::Warp));
            let recast = spell.object;
            settle(&mut s);
            let returned = s.game().state.zones.successor(recast).unwrap();
            assert!(permanent_of(&s, returned).is_some());
            assert_eq!(s.game().state[returned].name, front);
        }
    }
}

#[test]
fn tannuk_steadfast_second_grants_one_offer_without_replacing_printed_warp() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{keywords, top_spell},
        play::{castable, command, pay_rest},
    };
    use managym::{flow::cast_permission::PlayRoute, state::permission::PlayKeyword};

    let mut s = five_color_unfunded_setup(&[
        "Tannuk, Steadfast Second",
        "Bygone Colossus",
        "Gray Ogre",
        "Machinesmith Automaton",
    ]);
    let tannuk = s.force_permanent_on_battlefield(0, "Tannuk, Steadfast Second");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, tannuk).has(Keyword::Haste));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    let hand = force_new_card_in_hand(&mut s, 0, "Bygone Colossus");
    let both = force_new_card_in_hand(&mut s, 0, "Machinesmith Automaton");
    s.set_player_mana_pool(0, "8R");
    s.game_mut().skip_trivial = true;
    assert!(castable(&mut s, hand));
    assert_eq!(s.action_space().actions.iter().filter(|a| matches!(a,
        Action::CastSpell { object, route: Some(PlayRoute::Static { .. }), .. } if *object == both
    )).count(), 1, "a red artifact creature qualifies once");
    let route_is_granted = |a: &Action| {
        matches!(a, Action::CastSpell {
        object, route: Some(PlayRoute::Static { .. }), ..
    } if *object == hand)
    };
    let cast_count = |s: &crate::support::game::Scenario| {
        s.action_space()
            .actions
            .iter()
            .filter(|a| matches!(a, Action::CastSpell { object, .. } if *object == hand))
            .count()
    };
    assert_eq!(cast_count(&s), 3, "normal, printed Warp, granted Warp");
    assert_eq!(
        s.action_space()
            .actions
            .iter()
            .filter(|a| route_is_granted(a))
            .count(),
        1
    );
    let source = s.game().state.permanents[tannuk].as_ref().unwrap().object;
    let mut without = s.clone();
    move_card(&mut without, source, ZoneType::Graveyard);
    assert!(castable(&mut without, hand));
    assert_eq!(cast_count(&without), 2);
    assert!(!keywords(&without, ogre).has(Keyword::Haste));

    s.game_mut().skip_trivial = false;
    assert!(castable(&mut s, hand));
    command(&mut s, route_is_granted);
    pay_rest(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 3);
    assert!(spell.spent.was_cast_with(PlayKeyword::Warp));
    let stack = spell.object;
    move_card(&mut s, source, ZoneType::Graveyard);
    settle(&mut s);
    let entered = s.game().state.zones.successor(stack).unwrap();
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    let exiled = s.game().state.zones.successor(entered).unwrap();
    assert_eq!(s.game().state.zones.zone_of(exiled), Some(ZoneType::Exile));
}

fn astelli_position() -> (
    crate::support::game::Scenario,
    managym::state::game_object::ObjectId,
    [managym::state::game_object::ObjectId; 3],
) {
    use crate::support::game::force_new_card_in_hand;
    use managym::state::mana::ManaCost;

    let mut s = five_color_unfunded_setup(&[
        "Astelli Reclaimer",
        "Lumen-Class Frigate",
        "Gilded Lotus",
        "Omniscience",
        "Heartless Summoning",
        "Geistlight Snare",
        "Unsummon",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "8WW");
    let reclaimer = force_new_card_in_hand(&mut s, 0, "Astelli Reclaimer");
    let x = force_new_card_in_hand(&mut s, 0, "Lumen-Class Frigate");
    s.game_mut().state[x].mana_cost = Some(ManaCost::parse("{X}"));
    let two = force_new_card_in_hand(&mut s, 0, "Lumen-Class Frigate");
    let five = force_new_card_in_hand(&mut s, 0, "Gilded Lotus");
    let candidates = [x, two, five].map(|id| move_card(&mut s, id, ZoneType::Graveyard));
    (s, reclaimer, candidates)
}

fn assert_astelli_targets(
    s: &mut crate::support::game::Scenario,
    candidates: [managym::state::game_object::ObjectId; 3],
    valid: usize,
) {
    use managym::state::game_object::Target;

    for (index, card) in candidates.into_iter().enumerate() {
        assert_eq!(
            s.action_space().actions.iter().any(|a| matches!(
                a, Action::ChooseTarget { target: Target::GraveyardCard(id), .. } if *id == card
            )),
            index < valid,
            "graveyard card {index}",
        );
    }
    let chosen = candidates[valid - 1];
    assert!(s.choose_target(Target::GraveyardCard(chosen)));
    crate::support::play::resolve_top(s);
    let entered = s.game().state.zones.successor(chosen).unwrap();
    assert_eq!(
        s.game().state.zones.zone_of(entered),
        Some(ZoneType::Battlefield)
    );
}

#[test]
fn astelli_reclaimer_actual_spend() {
    use crate::support::{
        inspect::top_spell,
        play::{cast_card, resolve_top},
    };
    for (warp, reduction, amount, valid) in [
        (false, false, 5, 3),
        (true, false, 3, 2),
        (true, true, 1, 1),
    ] {
        let (mut s, reclaimer, candidates) = astelli_position();
        if reduction {
            s.force_permanent_on_battlefield(0, "Heartless Summoning");
        }
        if warp {
            cast_printed_warp(&mut s, reclaimer);
        } else {
            cast_card(&mut s, reclaimer);
        }
        assert_eq!(top_spell(&s).spent.total(), amount);
        resolve_top(&mut s);
        assert_astelli_targets(&mut s, candidates, valid);
    }
}

#[test]
fn astelli_reclaimer_free_cast_spent_zero_and_graveyard_x_is_zero() {
    use crate::support::{
        inspect::top_spell,
        play::{castable, command, pay_rest, resolve_top},
    };
    use managym::flow::cast_permission::PlayRoute;
    let (mut s, reclaimer, candidates) = astelli_position();
    s.force_permanent_on_battlefield(0, "Omniscience");
    assert!(castable(&mut s, reclaimer));
    command(&mut s, |a| {
        matches!(a, Action::CastSpell {
        object, route: Some(PlayRoute::Static { .. }), ..
    } if *object == reclaimer)
    });
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 0);
    resolve_top(&mut s);
    assert_astelli_targets(&mut s, candidates, 1);
}

#[test]
fn astelli_reclaimer_counter_tax_not_spent() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, choose, resolve_top},
    };
    use managym::state::game_object::Target;
    let (mut s, reclaimer, candidates) = astelli_position();
    cast_printed_warp(&mut s, reclaimer);
    let spell = top_spell(&s).object;
    s.pass_priority();
    s.set_player_mana_pool(1, "2U");
    let counter = force_new_card_in_hand(&mut s, 1, "Geistlight Snare");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(top_spell(&s).spent.total(), 3);
    resolve_top(&mut s);
    assert_astelli_targets(&mut s, candidates, 2);
}

#[test]
fn astelli_reclaimer_copy_spent_zero() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, resolve_top},
    };
    use managym::state::{
        ability::{CopyTargets, Effect, ObjectSelector, TargetSpec},
        game_object::Target,
    };
    let (mut s, reclaimer, candidates) = astelli_position();
    cast_printed_warp(&mut s, reclaimer);
    let original = top_spell(&s).object;
    let copy = force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.game_mut().state[copy].spell_effects = vec![Effect::CopySpell {
        what: ObjectSelector::target(TargetSpec::spell()),
        exceptions: Vec::new(),
        targets: CopyTargets::MayChooseNew,
    }]
    .into();
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, copy);
    assert!(s.choose_target(Target::StackSpell(original)));
    resolve_top(&mut s);
    assert_ne!(top_spell(&s).object, original);
    assert_eq!(top_spell(&s).spent.total(), 0);
    resolve_top(&mut s);
    assert_astelli_targets(&mut s, candidates, 1);
    assert!(
        s.game().state.delayed_triggers.is_empty(),
        "the copy wasn't warped"
    );
}

#[test]
fn warp_knight_and_wurm_repeat_their_entry_effects_on_normal_recast() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{now, zone_of},
        play::{cast_card, pay_rest},
    };

    for (name, mana, warp_mana) in [
        ("Knight Luminary", "3W", "1W"),
        ("Germinating Wurm", "4G", "1G"),
    ] {
        let mut s = five_color_unfunded_setup(&[name]);
        let card = force_new_card_in_hand(&mut s, 0, name);
        s.set_player_mana_pool(0, warp_mana);
        cast_printed_warp(&mut s, card);
        settle(&mut s);
        let check = |s: &crate::support::game::Scenario, entries| {
            if name == "Knight Luminary" {
                let soldiers = s.battlefield_permanents_named(0, "Human Soldier Token");
                assert_eq!(soldiers.len(), entries);
                assert!(soldiers
                    .iter()
                    .all(|id| s.game().characteristics(*id).pt() == (1, 1)));
            } else {
                s.assert_life(0, 20 + entries as i32 * 2);
            }
        };
        check(&s, 1);
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        s.advance_to_active_step(0, StepKind::Main);
        let exiled = now(&s, card);
        s.set_player_mana_pool(0, mana);
        cast_card(&mut s, exiled);
        pay_rest(&mut s);
        settle(&mut s);
        check(&s, 2);
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    }
}

#[test]
fn warp_eusocial_engineering_creates_robots_only_for_its_controllers_lands() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{now, zone_of},
        play::{cast_card, pay_rest, play_land_as},
    };

    let name = "Eusocial Engineering";
    let mut s = five_color_unfunded_setup(&[name]);
    let card = force_new_card_in_hand(&mut s, 0, name);
    s.set_player_mana_pool(0, "1G");
    cast_printed_warp(&mut s, card);
    settle(&mut s);
    play_land_as(&mut s, 0, "Forest");
    settle(&mut s);
    let robots = s.battlefield_permanents_named(0, "Robot Token");
    assert_eq!(robots.len(), 1);
    assert_eq!(s.game().characteristics(robots[0]).pt(), (2, 2));

    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::Main);
    let exiled = now(&s, card);
    s.set_player_mana_pool(0, "3GG");
    cast_card(&mut s, exiled);
    pay_rest(&mut s);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    play_land_as(&mut s, 1, "Forest");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token"), robots);
    s.advance_to_active_step(0, StepKind::Main);
    play_land_as(&mut s, 0, "Island");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 2);
}

#[test]
fn warp_red_tiger_mechan_can_attack_before_its_delayed_exile() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{permanent_of, zone_of},
    };
    let name = "Red Tiger Mechan";
    let mut s = five_color_unfunded_setup(&[name]);
    let card = force_new_card_in_hand(&mut s, 0, name);
    s.set_player_mana_pool(0, "1R");
    cast_printed_warp(&mut s, card);
    settle(&mut s);
    let tiger = permanent_of(&s, card).unwrap();
    s.advance_to_step(StepKind::DeclareAttackers);
    assert!(has_action(
        &s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == tiger)
    ));
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn warp_cryologist_and_hellkite_offer_only_opposing_creatures() {
    use crate::support::{game::force_new_card_in_hand, inspect::permanent, play::pass_until};
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};

    for (name, mana) in [("Sinister Cryologist", "U"), ("Nova Hellkite", "2R")] {
        let mut s = five_color_unfunded_setup(&[name, "Hill Giant", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Hill Giant");
        let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
        let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = force_new_card_in_hand(&mut s, 0, name);
        s.set_player_mana_pool(0, mana);
        cast_printed_warp(&mut s, card);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        let mut targets = s.action_space().actions.iter().filter_map(|a| match a {
            Action::ChooseTarget { target, .. } => Some(*target),
            _ => None,
        });
        let expected = [Target::Permanent(victim), Target::Permanent(other)];
        assert!(targets.clone().all(|t| expected.contains(&t)));
        assert_eq!(targets.by_ref().count(), 2);
        assert!(s.choose_target(Target::Permanent(victim)));
        let mut departed = s.clone();
        move_card(&mut departed, card_of(&s, victim), ZoneType::Hand);
        settle(&mut departed);
        assert_eq!(departed.game().characteristics(other).pt(), (2, 2));
        assert_eq!(permanent(&departed, other).damage, 0);
        settle(&mut s);
        if name == "Sinister Cryologist" {
            assert_eq!(s.game().characteristics(victim).pt(), (0, 3));
            s.advance_to_active_step(1, StepKind::Main);
            assert_eq!(s.game().characteristics(victim).pt(), (3, 3));
        } else {
            assert_eq!(permanent(&s, victim).damage, 1);
        }
    }
}

#[test]
fn warp_weftblade_accepts_zero_to_two_targets_and_keeps_the_legal_survivor() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::counters,
        play::{choose, pass_until},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let name = "Weftblade Enhancer";
    let mut s = five_color_unfunded_setup(&[name, "Hill Giant", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Hill Giant");
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = force_new_card_in_hand(&mut s, 0, name);
    s.set_player_mana_pool(0, "2W");
    cast_printed_warp(&mut s, card);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let decline = |a: &Action| matches!(a, Action::Decline { .. });
    let mut zero = s.clone();
    choose(&mut zero, decline);
    settle(&mut zero);
    assert_eq!(counters(&zero, first), 0);
    assert_eq!(counters(&zero, second), 0);

    assert!(s.choose_target(Target::Permanent(first)));
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == first)
    ));
    let mut one = s.clone();
    choose(&mut one, decline);
    settle(&mut one);
    assert_eq!(counters(&one, first), 1);
    assert_eq!(counters(&one, second), 0);

    assert!(s.choose_target(Target::Permanent(second)));
    let mut two = s.clone();
    settle(&mut two);
    assert_eq!(counters(&two, first), 1);
    assert_eq!(counters(&two, second), 1);
    let departing = card_of(&s, first);
    move_card(&mut s, departing, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(counters(&s, second), 1);
}

#[test]
fn station_elevator_keeps_colorless_and_opens_all_five_colors_at_twenty() {
    use crate::support::play::{choose, fork_choosing};
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["The Eternity Elevator", "Gray Ogre"]);
    s.allow_priority_floats();
    let elevator = s.force_permanent_on_battlefield(0, "The Eternity Elevator");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fixed = |a: &Action| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == elevator);
    let charged = |a: &Action| matches!(a, Action::ActivateAbility { permanent, ability_index: 2, .. } if *permanent == elevator);
    set_counters(&mut s, elevator, CounterKind::Charge, 19);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, charged));
    activate(&mut s, elevator, 1);
    if s.game().state.stack_objects.is_empty() {
        let object = card_of(&s, ogre);
        select_card(&mut s, object);
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, elevator, CounterKind::Charge), 21);
    assert!(!s.game().characteristics(elevator).is_creature());

    let mut fixed_fork = fork_choosing(&s, fixed);
    if fixed_fork.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
        choose(&mut fixed_fork, |a| {
            matches!(a, Action::ChooseMode { mode: 0, .. })
        });
    }
    assert_eq!(
        fixed_fork.game().state.players[0].mana_pool.mana(),
        &Mana::parse("CCC")
    );
    set_counters(&mut s, elevator, CounterKind::Charge, 20);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(has_action(&s, charged));
    set_counters(&mut s, elevator, CounterKind::Charge, 19);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, charged), "charge loss removes the ability");
    set_counters(&mut s, elevator, CounterKind::Charge, 21);
    activate(&mut s, elevator, 2);
    assert_eq!(
        s.action_space()
            .actions
            .iter()
            .filter(|action| matches!(action, Action::ChooseMode { .. }))
            .count(),
        5
    );
    let mut outputs = Vec::new();
    for index in 0..5 {
        let fork = fork_choosing(
            &s,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == index),
        );
        assert!(tapped(&fork, elevator));
        outputs.push(fork.game().state.players[0].mana_pool.mana().clone());
    }
    for color in ["W", "U", "B", "R", "G"] {
        assert!(outputs.contains(&Mana::parse(&color.repeat(21))), "{color}");
    }
}

#[test]
fn station_elevator_automatically_funds_a_colored_spell_until_charge_loss() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, top_spell},
        play::cast_card,
    };

    let mut s = five_color_unfunded_setup(&["The Eternity Elevator", "Serra Angel"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let elevator = s.force_permanent_on_battlefield(0, "The Eternity Elevator");
    let spell = force_new_card_in_hand(&mut s, 0, "Serra Angel");

    for (charge, castable) in [(19, false), (20, true), (19, false), (20, true)] {
        set_counters(&mut s, elevator, CounterKind::Charge, charge);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, spell), castable, "charge={charge}");
    }
    cast_card(&mut s, spell);
    assert!(tapped(&s, elevator));
    assert_eq!(top_spell(&s).spent.total(), 5);
}

#[test]
fn station_uthros_requires_other_blue_and_counts_only_controlled_artifacts() {
    use crate::support::play::{pay_rest, play_land, tap_for_mana};
    use managym::state::mana::Mana;

    for payment in [ManaPayment::Manual, ManaPayment::Auto] {
        let mut s = five_color_unfunded_setup(&[
            "Uthros, Titanic Godcore",
            "The Eternity Elevator",
            "Lumen-Class Frigate",
            "Hill Giant",
        ]);
        s.game_mut().mana_payment[0] = payment;
        s.allow_priority_floats();
        let planet = play_land(&mut s, "Uthros, Titanic Godcore");
        assert!(tapped(&s, planet));
        s.game_mut().state.permanents[planet]
            .as_mut()
            .unwrap()
            .tapped = false;
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        s.force_permanent_on_battlefield(0, "The Eternity Elevator");
        s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
        s.force_permanent_on_battlefield(1, "The Eternity Elevator");
        let charged = |a: &Action| matches!(a, Action::ActivateAbility { permanent, ability_index: 2, .. } if *permanent == planet);
        set_counters(&mut s, planet, CounterKind::Charge, 11);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.set_player_mana_pool(0, "U");
        assert!(!has_action(&s, charged));
        s.set_player_mana_pool(0, "");
        activate(&mut s, planet, 1);
        if s.game().state.stack_objects.is_empty() {
            let object = card_of(&s, giant);
            select_card(&mut s, object);
        }
        settle(&mut s);
        assert_eq!(counters_of(&s, planet, CounterKind::Charge), 14);
        let view = s.game().characteristics(planet);
        assert!(view.is_land());
        assert!(!view.is_creature());
        assert!(!has_action(&s, charged), "Uthros cannot pay its own blue");

        let mut base = s.clone();
        tap_for_mana(&mut base, planet);
        assert_eq!(
            base.game().state.players[0].mana_pool.mana(),
            &Mana::parse("U")
        );

        s.set_player_mana_pool(0, "U");
        set_counters(&mut s, planet, CounterKind::Charge, 11);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!has_action(&s, charged), "charge loss removes the ability");
        set_counters(&mut s, planet, CounterKind::Charge, 12);
        activate(&mut s, planet, 2);
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
            pay_rest(&mut s);
        }
        assert!(tapped(&s, planet));
        assert!(s.game().state.stack_objects.is_empty());
        assert_eq!(
            s.game().state.players[0].mana_pool.mana(),
            &Mana::parse("UU")
        );
    }
}

#[test]
fn station_other_animation_sets_base_stats() {
    for (name, threshold, keyword) in [
        ("Lumen-Class Frigate", 12, Keyword::Lifelink),
        (GREENHOUSE, 8, Keyword::Trample),
    ] {
        let mut s = five_color_unfunded_setup(&[name]);
        let ship = s.force_permanent_on_battlefield(0, name);
        set_counters(&mut s, ship, CounterKind::Charge, threshold - 1);
        until_end_of_turn(&mut s, ship, Modification::BecomeCreature);
        let view = s.game().characteristics(ship);
        assert!(view.is_creature());
        assert_eq!((view.power, view.toughness), (0, 0));

        until_end_of_turn(
            &mut s,
            ship,
            Modification::SetBasePt {
                power: Some(2.into()),
                toughness: Some(4.into()),
            },
        );
        for (charge, active) in [
            (threshold - 1, false),
            (threshold, true),
            (threshold - 1, false),
        ] {
            set_counters(&mut s, ship, CounterKind::Charge, charge);
            let view = s.game().characteristics(ship);
            assert!(view.is_creature());
            assert_eq!((view.power, view.toughness), (2, 4));
            assert_eq!(view.keywords.has(keyword), active);
        }
    }
}

#[test]
fn station_galvanizing_sawship_charges_and_tears_down() {
    let mut s = five_color_unfunded_setup(&["Galvanizing Sawship", "Hill Giant"]);
    let ship = s.force_permanent_on_battlefield(0, "Galvanizing Sawship");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let contributor = card_of(&s, giant);
    for expected in [3, 6] {
        s.game_mut().state.permanents[giant]
            .as_mut()
            .unwrap()
            .tapped = false;
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, ship, 0);
        if s.game().state.stack_objects.is_empty() {
            select_card(&mut s, contributor);
        }
        settle(&mut s);
        assert_eq!(counters_of(&s, ship, CounterKind::Charge), expected);
        let view = s.game().characteristics(ship);
        assert!(view.is_creature());
        assert_eq!((view.power, view.toughness), (6, 5));
        assert!(view.keywords.has(Keyword::Flying));
        assert!(view.keywords.has(Keyword::Haste));
    }
    set_counters(&mut s, ship, CounterKind::Charge, 2);
    let view = s.game().characteristics(ship);
    assert!(!view.is_creature());
    assert!(!view.keywords.has(Keyword::Flying));
    assert!(!view.keywords.has(Keyword::Haste));
}

#[test]
fn station_wedgelight_rammer_uses_its_new_robot() {
    use crate::support::{inspect::permanent_of, play::enter_and_settle};

    let mut s = five_color_unfunded_setup(&["Wedgelight Rammer"]);
    let object = enter_and_settle(&mut s, "Wedgelight Rammer");
    let ship = permanent_of(&s, object).unwrap();
    let robots = s.battlefield_permanents_named(0, "Robot Token");
    assert_eq!(robots.len(), 1);
    let robot = card_of(&s, robots[0]);
    set_counters(&mut s, ship, CounterKind::Charge, 7);
    assert!(!s.game().characteristics(ship).is_creature());
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, ship, 0);
    if s.game().state.stack_objects.is_empty() {
        select_card(&mut s, robot);
    }
    settle(&mut s);
    assert!(tapped(&s, robots[0]));

    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 9);
    let view = s.game().characteristics(ship);
    assert!(view.is_creature());
    assert_eq!((view.power, view.toughness), (3, 4));
    assert!(view.keywords.has(Keyword::Flying));
    assert!(view.keywords.has(Keyword::FirstStrike));
}

const GREENHOUSE: &str = "Atmospheric Greenhouse";

#[test]
fn station_printed_thresholds() {
    use crate::support::{inspect::permanent_of, play::enter_and_settle};

    let mut s = five_color_unfunded_setup(&[GREENHOUSE, "Hill Giant", "Sol Ring"]);
    let ally = s.force_permanent_on_battlefield(0, "Hill Giant");
    let foe = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let object = enter_and_settle(&mut s, GREENHOUSE);
    let ship = permanent_of(&s, object).unwrap();
    for (id, count) in [(ally, 1), (foe, 0), (ring, 0), (ship, 0)] {
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), count);
    }

    for (charge, active) in [(7, false), (8, true), (7, false)] {
        set_counters(&mut s, ship, CounterKind::Charge, charge);
        let view = s.game().characteristics(ship);
        assert!(view.types.is_artifact());
        assert_eq!(view.is_creature(), active);
        assert_eq!(view.keywords.has(Keyword::Flying), active);
        assert_eq!(view.keywords.has(Keyword::Trample), active);
        assert_eq!(
            (view.power, view.toughness),
            if active { (5, 4) } else { (0, 0) }
        );
    }
}

#[test]
fn station_paid_tap_is_sorcery_speed() {
    let mut s = five_color_unfunded_setup(&[GREENHOUSE, "Hill Giant", "Gray Ogre"]);
    let ship = s.force_permanent_on_battlefield(0, GREENHOUSE);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    set_counters(&mut s, ship, CounterKind::Charge, 8);
    activate(&mut s, ship, 0);
    let contributor = card_of(&s, giant);
    assert_eq!(offered_cards(&s), [contributor]);
    select_card(&mut s, contributor);
    settle(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 11);
    s.game_mut().state.permanents[giant]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == ship)
    ));
}

#[test]
fn station_live_and_departure_lki() {
    for (pump, depart, expected) in [(2, false, 7), (3, true, 8), (-4, false, 2)] {
        let mut s = five_color_unfunded_setup(&[GREENHOUSE, "Hill Giant"]);
        let ship = s.force_permanent_on_battlefield(0, GREENHOUSE);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let contributor = card_of(&s, giant);
        set_counters(&mut s, ship, CounterKind::Charge, 2);
        activate(&mut s, ship, 0);
        select_card(&mut s, contributor);
        until_end_of_turn(&mut s, giant, Modification::pump(pump, 0));
        if depart {
            move_card(&mut s, contributor, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(counters_of(&s, ship, CounterKind::Charge), expected);
    }
}

#[test]
fn station_copy_keeps_striation_without_counters() {
    use crate::support::{
        inspect::permanent_of,
        play::{cast, resolve_top},
    };

    let mut s = five_color_unfunded_setup(&[GREENHOUSE, "Copy Artifact", "Hill Giant"]);
    let ship = s.force_permanent_on_battlefield(0, GREENHOUSE);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, ship, CounterKind::Charge, 8);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let copy = cast(&mut s, "Copy Artifact");
    resolve_top(&mut s);
    assert!(s.choose_target(managym::state::target::Target::Permanent(ship)));
    settle(&mut s);
    let copy = permanent_of(&s, copy).unwrap();
    assert_eq!(counters_of(&s, copy, CounterKind::Charge), 0);
    let view = s.game().characteristics(copy);
    assert!(!view.is_creature());
    assert_eq!(view.activated_abilities.len(), 1);
    set_counters(&mut s, copy, CounterKind::Charge, 8);
    let view = s.game().characteristics(copy);
    assert!(view.is_creature() && view.keywords.has(Keyword::Trample));
    assert_eq!((view.power, view.toughness), (5, 4));
}

#[test]
fn station_spacecraft_is_only_a_subtype() {
    let mut s = five_color_unfunded_setup(&[GREENHOUSE, "Hill Giant"]);
    let ship = s.force_permanent_on_battlefield(0, GREENHOUSE);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    until_end_of_turn(&mut s, ship, Modification::LoseAllAbilities);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s
        .game()
        .characteristics(ship)
        .subtypes
        .iter()
        .any(|ty| ty == "Spacecraft"));
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == ship)
    ));
}

#[test]
fn station_printed_pt_not_live_off_battlefield() {
    use crate::support::{game::force_new_card_in_hand, inspect::now, play::cast_card};

    let mut s = five_color_unfunded_setup(&[GREENHOUSE]);
    let card = force_new_card_in_hand(&mut s, 0, GREENHOUSE);
    for zone in [ZoneType::Hand, ZoneType::Stack, ZoneType::Graveyard] {
        let object = now(&s, card);
        assert_eq!(s.game().state.zones.zone_of(object), Some(zone));
        assert_eq!(
            (
                s.game().state[object].power,
                s.game().state[object].toughness
            ),
            (None, None)
        );
        match zone {
            ZoneType::Hand => {
                s.set_player_mana_pool(0, "4G");
                s.game_mut().mana_payment[0] = ManaPayment::Auto;
                cast_card(&mut s, card);
            }
            ZoneType::Stack => {
                move_card(&mut s, object, ZoneType::Graveyard);
            }
            _ => {}
        }
    }
}

#[test]
fn station_control_age_not_animation_age() {
    use crate::support::{game::combat_priority_setup, play::pass_until};
    use managym::agent::action::ActionSpaceKind;

    let mut s = combat_priority_setup(&[GREENHOUSE, "Hill Giant"]);
    let old = s.force_permanent_on_battlefield(0, GREENHOUSE);
    crate::support::game::clear_summoning_sickness(&mut s, old);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.advance_to_active_step(0, StepKind::Main);
    let new = s.force_permanent_on_battlefield(0, GREENHOUSE);
    set_counters(&mut s, new, CounterKind::Charge, 8);
    set_counters(&mut s, old, CounterKind::Charge, 5);
    activate(&mut s, old, 0);
    let contributor = card_of(&s, giant);
    select_card(&mut s, contributor);
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    assert!(has_action(
        &s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == old)
    ));
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == new)
    ));
}

#[test]
fn station_pinnacle_can_decline_or_hit_a_creature() {
    use crate::support::{inspect::zone_of, play::enter_until_target};
    use managym::state::target::Target;

    for hit in [false, true] {
        let mut s = five_color_unfunded_setup(&["Pinnacle Kill-Ship", "Hill Giant", "Sol Ring"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let card = card_of(&s, giant);
        s.force_permanent_on_battlefield(1, "Sol Ring");
        enter_until_target(&mut s, "Pinnacle Kill-Ship");
        let targets: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::ChooseTarget { target, .. } => Some(*target),
                _ => None,
            })
            .collect();
        assert_eq!(targets, [Target::Permanent(giant)]);
        if hit {
            assert!(s.choose_target(Target::Permanent(giant)));
        }
        settle(&mut s);
        assert_eq!(
            zone_of(&s, card),
            Some(if hit {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }
}

#[test]
fn station_warmaker_counts_artifacts_at_resolution() {
    use crate::support::{inspect::permanent, play::enter_until_target};
    use managym::state::target::Target;

    let mut s = five_color_unfunded_setup(&["Warmaker Gunship", "Hill Giant", "Sol Ring"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    until_end_of_turn(&mut s, giant, Modification::pump(0, 3));
    s.force_permanent_on_battlefield(0, "Hill Giant");
    enter_until_target(&mut s, "Warmaker Gunship");
    assert!(s.choose_target(Target::Permanent(giant)));
    s.force_permanent_on_battlefield(0, "Sol Ring");
    s.game_mut()
        .create_token("token.robot_2_2", PlayerId(0))
        .unwrap();
    settle(&mut s);
    assert_eq!(permanent(&s, giant).damage, 3);
}

#[test]
fn station_scanship_draws_two_then_requires_a_discard() {
    use crate::support::{
        game::{clear_hand, pin_top},
        inspect::zone_of,
        play::{cast, pass_until},
    };

    let mut s = five_color_unfunded_setup(&["Uthros Scanship", "Hill Giant", "Gray Ogre"]);
    clear_hand(&mut s, 0);
    s.set_player_mana_pool(0, "3U");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, "Uthros Scanship");
    pin_top(&mut s, &["Hill Giant", "Gray Ogre"]);
    pass_until(&mut s, managym::agent::action::ActionSpaceKind::Discard);
    let choices = offered_cards(&s);
    assert_eq!(choices.len(), 2);
    assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
    for card in choices {
        let mut fork = fork_selecting(&s, card);
        settle(&mut fork);
        assert_eq!(zone_of(&fork, card), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }
}

#[test]
fn station_crusher_damage_and_pump_are_independent_of_animation() {
    use crate::support::{
        inspect::permanent_of,
        play::{enter_until_target, settle_targeting_opponent},
    };

    let mut s = five_color_unfunded_setup(&["Debris Field Crusher"]);
    let object = enter_until_target(&mut s, "Debris Field Crusher");
    settle_targeting_opponent(&mut s);
    s.assert_life(1, 17);
    let ship = permanent_of(&s, object).unwrap();
    assert!(!s.game().characteristics(ship).is_creature());
    s.set_player_mana_pool(0, "1R");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    activate(&mut s, ship, 1);
    settle(&mut s);
    set_counters(&mut s, ship, CounterKind::Charge, 8);
    let view = s.game().characteristics(ship);
    assert_eq!((view.power, view.toughness), (3, 5));
    assert!(view.keywords.has(Keyword::Flying));
}

#[test]
fn station_other_effects_can_cross_threshold() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, choose, resolve_top},
    };
    use managym::state::{ability::Effect, target::Target};

    let mut s = five_color_unfunded_setup(&[GREENHOUSE, "Unsummon", "Sol Ring"]);
    let ship = s.force_permanent_on_battlefield(0, GREENHOUSE);
    let other = s.force_permanent_on_battlefield(0, "Sol Ring");
    set_counters(&mut s, other, CounterKind::Charge, 1);
    let spell = force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.game_mut().state[spell].spell_effects = vec![Effect::Proliferate].into();
    set_counters(&mut s, ship, CounterKind::Charge, 7);
    s.set_player_mana_pool(0, "U");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ship)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, other, CounterKind::Charge), 1);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 8);
    assert!(s.game().characteristics(ship).is_creature());
    set_counters(&mut s, ship, CounterKind::Charge, 7);
    assert!(!s.game().characteristics(ship).is_creature());
}

#[test]
fn void_decode_transmissions_counts_an_opponents_countered_warp() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{hand, top_spell, zone_of},
        play::cast_card,
    };
    use managym::state::game_object::Target;

    for warp in [false, true] {
        let mut s = five_color_setup(&[
            "Bygone Colossus",
            "High Fae Trickster",
            "Unravel",
            "Decode Transmissions",
        ]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.force_permanent_on_battlefield(1, "High Fae Trickster");
        let colossus = force_new_card_in_hand(&mut s, 1, "Bygone Colossus");
        s.pass_priority();
        s.set_player_mana_pool(1, "9");
        if warp {
            cast_printed_warp(&mut s, colossus);
        } else {
            cast_card(&mut s, colossus);
        }
        let spell = top_spell(&s).object;
        s.pass_priority();
        let unravel = force_new_card_in_hand(&mut s, 0, "Unravel");
        cast_card(&mut s, unravel);
        assert!(s.choose_target(Target::StackSpell(spell)));
        settle(&mut s);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        assert!(s.game().state.delayed_triggers.is_empty());

        let decode = force_new_card_in_hand(&mut s, 0, "Decode Transmissions");
        let before = hand(&s, 0).len();
        cast_card(&mut s, decode);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + 1, "cast one and draw two");
        assert_eq!(
            [s.life(0), s.life(1)],
            if warp { [20, 18] } else { [18, 20] }
        );
    }
}

#[test]
fn void_end_step_requires_event_before_trigger() {
    use crate::support::{game::five_color_setup, inspect::hand};

    for departure in ["land", "token", "late"] {
        let mut s = five_color_setup(&["Insatiable Skittermaw", "Voidforged Titan"]);
        let skittermaw = s.force_permanent_on_battlefield(0, "Insatiable Skittermaw");
        s.force_permanent_on_battlefield(0, "Voidforged Titan");
        let land = s.force_permanent_on_battlefield(1, "Mountain");
        let land = s.game().state.permanents[land].as_ref().unwrap().object;
        let token = s
            .game_mut()
            .create_token("token.robot_2_2", PlayerId(1))
            .unwrap();
        let token = s.game().state.permanents[token].as_ref().unwrap().object;
        move_card(&mut s, land, ZoneType::Hand);
        if departure == "token" {
            move_card(&mut s, token, ZoneType::Hand);
        }
        let before = hand(&s, 0).len();
        s.advance_to_step(StepKind::End);
        if departure == "late" {
            assert!(s.game().state.stack_objects.is_empty());
            move_card(&mut s, token, ZoneType::Hand);
        }
        settle(&mut s);

        let expected = usize::from(departure == "token");
        assert_eq!(hand(&s, 0).len(), before + expected);
        assert_eq!(s.life(0), 20 - expected as i32);
        assert_eq!(
            counters_of(&s, skittermaw, CounterKind::PlusOnePlusOne),
            expected as i32
        );
    }
}

#[test]
fn void_trajectory_checks_history_on_resolution() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::cast_card,
    };
    use managym::state::game_object::Target;

    for response in ["none", "phase out", "bounce another", "bounce target"] {
        let mut s = five_color_setup(&["Hill Giant", "Gray Ogre", "Tragic Trajectory", "Unsummon"]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        // Keep the target alive so both exact modifiers can be inspected.
        until_end_of_turn(&mut s, giant, Modification::pump(8, 8));
        let target = s.game().state.permanents[giant].as_ref().unwrap().object;
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let trajectory = force_new_card_in_hand(&mut s, 0, "Tragic Trajectory");
        cast_card(&mut s, trajectory);
        assert!(s.choose_target(Target::Permanent(giant)));
        match response {
            "phase out" => {
                s.game_mut().phase_out([ogre]);
            }
            "bounce another" | "bounce target" => {
                s.pass_priority();
                let unsummon = force_new_card_in_hand(&mut s, 1, "Unsummon");
                cast_card(&mut s, unsummon);
                assert!(
                    s.choose_target(Target::Permanent(if response == "bounce target" {
                        giant
                    } else {
                        ogre
                    }))
                );
            }
            _ => {}
        }
        settle(&mut s);
        assert_eq!(
            zone_of(&s, target),
            Some(match response {
                "bounce target" => ZoneType::Hand,
                _ => ZoneType::Battlefield,
            })
        );
        if response != "bounce target" {
            let view = s.game().characteristics(giant);
            let expected = if response == "bounce another" { 1 } else { 9 };
            assert_eq!(
                (view.power, view.toughness),
                (expected, expected),
                "{response}"
            );
        }
    }
}

#[test]
fn void_temporal_intervention_price_order() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, castable, pay_rest, tap_for_mana, target_opponent},
    };

    for depart_before_lock in [false, true] {
        let mut s =
            five_color_unfunded_setup(&["Temporal Intervention", "Thalia, Guardian of Thraben"]);
        s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
        let treasure = s
            .game_mut()
            .create_token("token.treasure", PlayerId(0))
            .unwrap();
        let intervention = force_new_card_in_hand(&mut s, 0, "Temporal Intervention");

        if depart_before_lock {
            let object = card_of(&s, treasure);
            move_card(&mut s, object, ZoneType::Graveyard);
            s.set_player_mana_pool(0, "B");
            assert!(!castable(&mut s, intervention), "Thalia still adds one");
            s.set_player_mana_pool(0, "1B");
        } else {
            // The Treasure can fund the last generic pip, but its sacrifice
            // during mana activation is too late for Void (CR 601.2f–g).
            s.set_player_mana_pool(0, "2B");
        }
        assert!(castable(&mut s, intervention));
        cast_card(&mut s, intervention);
        target_opponent(&mut s);
        if !depart_before_lock {
            tap_for_mana(&mut s, treasure);
        }
        pay_rest(&mut s);

        let spell = top_spell(&s);
        assert_eq!(
            spell.spent.mana().len(),
            if depart_before_lock { 2 } else { 4 }
        );
        assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 3);
    }
}

#[test]
fn void_temporal_intervention_reveals_hand_and_discards_only_nonlands() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::zone_of,
        play::{cast, spend_colorless, target_opponent},
    };

    crate::assert_revealed_discard(
        "Temporal Intervention",
        &["Gray Ogre", "Lightning Bolt", "Giant Growth"],
    );

    let mut s = five_color_setup(&["Temporal Intervention"]);
    let land = move_from_library(&mut s, 1, "Forest", ZoneType::Hand);
    cast(&mut s, "Temporal Intervention");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Hand));
    assert_eq!(
        s.game().state.players[1]
            .known_hand
            .get(&s.game().state[land].definition_id),
        Some(&1),
    );
}

fn history_setup(names: &[&str]) -> crate::support::game::Scenario {
    let mut cards = vec!["Gray Ogre", "Counterspell"];
    cards.extend_from_slice(names);
    let mut s = crate::support::game::five_color_setup(&cards);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s
}

fn history_cast(s: &mut crate::support::game::Scenario, name: &str) {
    use crate::support::{game::force_new_card_in_hand, play::cast_card};

    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
}

fn history_counter_spell(s: &mut crate::support::game::Scenario) {
    use crate::support::{
        game::force_new_card_in_hand, inspect::stack_spell_card, play::cast_card,
    };
    use managym::state::game_object::Target;

    let spell = stack_spell_card(s, "Gray Ogre");
    s.pass_priority();
    let counter = force_new_card_in_hand(s, 1, "Counterspell");
    cast_card(s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(s);
}

#[test]
fn history_brightspear_own_and_failed_resolution_casts_count() {
    let mut s = history_setup(&["Brightspear Zealot"]);
    history_cast(&mut s, "Brightspear Zealot");
    settle(&mut s);
    let zealot = crate::support::inspect::permanent_named(&s, "Brightspear Zealot");
    assert_eq!(s.game().characteristics(zealot).pt(), (2, 4));
    history_cast(&mut s, "Gray Ogre");
    assert_eq!(s.game().characteristics(zealot).pt(), (4, 4));
    history_counter_spell(&mut s);
    assert_eq!(s.game().characteristics(zealot).pt(), (4, 4));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(zealot).pt(), (2, 4));
}

#[test]
fn history_zenith_first_self_second_spell() {
    use crate::support::play::choose_mode;
    let mut s = history_setup(&["Cosmogrand Zenith"]);
    history_cast(&mut s, "Cosmogrand Zenith");
    settle(&mut s);
    history_cast(&mut s, "Gray Ogre");
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        2
    );
}

#[test]
fn history_zenith_trigger_above_second_spell() {
    use crate::support::play::{choose_mode, resolve_top};

    for counter in [false, true] {
        let mut s = history_setup(&["Cosmogrand Zenith", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        history_cast(&mut s, "Cosmogrand Zenith");
        settle(&mut s);
        let zenith = crate::support::inspect::permanent_named(&s, "Cosmogrand Zenith");
        history_cast(&mut s, "Gray Ogre");
        choose_mode(&mut s, 1);
        if counter {
            history_counter_spell(&mut s);
            assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
        } else {
            resolve_top(&mut s);
            assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
            settle(&mut s);
            assert_eq!(
                crate::support::inspect::counters(
                    &s,
                    crate::support::inspect::permanent_named(&s, "Gray Ogre")
                ),
                0
            );
        }
        for creature in [giant, zenith] {
            assert_eq!(crate::support::inspect::counters(&s, creature), 1);
        }
    }
}

#[test]
fn history_operative_cast_first_vs_second() {
    for first in [true, false] {
        let mut s = history_setup(&["Illvoi Operative"]);
        for name in if first {
            ["Illvoi Operative", "Gray Ogre"]
        } else {
            ["Gray Ogre", "Illvoi Operative"]
        } {
            history_cast(&mut s, name);
            settle(&mut s);
        }
        let operative = crate::support::inspect::permanent_named(&s, "Illvoi Operative");
        assert_eq!(
            crate::support::inspect::counters(&s, operative),
            i32::from(first)
        );
    }
}

#[test]
fn history_operative_trigger_above_second_spell() {
    let mut s = history_setup(&["Illvoi Operative"]);
    history_cast(&mut s, "Illvoi Operative");
    settle(&mut s);
    history_cast(&mut s, "Gray Ogre");
    history_counter_spell(&mut s);
    let operative = crate::support::inspect::permanent_named(&s, "Illvoi Operative");
    assert_eq!(crate::support::inspect::counters(&s, operative), 1);
}

#[test]
fn history_lightsmith_own_cast_counts() {
    use crate::support::inspect::hand;
    let mut s = history_setup(&["Sunstar Lightsmith"]);
    history_cast(&mut s, "Sunstar Lightsmith");
    settle(&mut s);
    let smith = crate::support::inspect::permanent_named(&s, "Sunstar Lightsmith");
    let before = hand(&s, 0).len();
    history_cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    history_cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert_eq!(crate::support::inspect::counters(&s, smith), 1);
}

#[test]
fn history_lightsmith_trigger_above_second_spell() {
    let mut s = history_setup(&["Sunstar Lightsmith"]);
    history_cast(&mut s, "Sunstar Lightsmith");
    settle(&mut s);
    let before = crate::support::inspect::hand(&s, 0).len();
    history_cast(&mut s, "Gray Ogre");
    history_counter_spell(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 1);
    assert_eq!(
        crate::support::inspect::counters(
            &s,
            crate::support::inspect::permanent_named(&s, "Sunstar Lightsmith")
        ),
        1
    );
}

#[test]
fn history_monitor_own_cast_counts() {
    let mut s = history_setup(&["Station Monitor"]);
    history_cast(&mut s, "Station Monitor");
    settle(&mut s);
    for _ in 0..2 {
        history_cast(&mut s, "Gray Ogre");
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Drone Token").len(), 1);
    }
}

#[test]
fn history_monitor_trigger_above_second_spell() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    for flying in [false, true] {
        let mut s = history_setup(&["Station Monitor", "Serra Angel", "Giant Spider"]);
        history_cast(&mut s, "Station Monitor");
        settle(&mut s);
        history_cast(&mut s, "Gray Ogre");
        history_counter_spell(&mut s);
        let drone = crate::support::inspect::permanent_named(&s, "Drone Token");
        let spider = s.force_permanent_on_battlefield(0, "Giant Spider");
        let attacker =
            s.force_permanent_on_battlefield(1, if flying { "Serra Angel" } else { "Gray Ogre" });
        s.advance_to_active_step(1, StepKind::BeginningOfCombat);
        clear_summoning_sickness(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        let mut drone_offered = false;
        let mut spider_offered = false;
        while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            for action in &s.action_space().actions {
                if let Action::DeclareBlocker {
                    blocker,
                    attacker: Some(target),
                    ..
                } = action
                {
                    assert_eq!(*target, attacker);
                    drone_offered |= *blocker == drone;
                    spider_offered |= *blocker == spider;
                }
            }
            s.decline_block();
        }
        assert!(spider_offered);
        assert_eq!(drone_offered, flying);
    }
}

#[test]
fn history_infiltrator_casts_not_resolutions_gate_blocking() {
    use crate::support::{game::clear_summoning_sickness, play::pass_until};
    use managym::agent::action::ActionSpaceKind;

    for second in [false, true] {
        let mut s = history_setup(&["Illvoi Infiltrator", "Hill Giant"]);
        history_cast(&mut s, "Illvoi Infiltrator");
        settle(&mut s);
        let rogue = crate::support::inspect::permanent_named(&s, "Illvoi Infiltrator");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        for id in [rogue, giant] {
            clear_summoning_sickness(&mut s, id);
        }
        if second {
            history_cast(&mut s, "Gray Ogre");
            history_counter_spell(&mut s);
        }
        let before = crate::support::inspect::hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        crate::support::play::attack_with_group(&mut s, &[rogue, giant]);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        let block_rogue = |a: &Action| matches!(a, Action::DeclareBlocker { attacker: Some(id), .. } if *id == rogue);
        assert_eq!(has_action(&s, block_rogue), !second);
        if !second {
            crate::support::play::choose(&mut s, block_rogue);
        }
        s.advance_to_step(StepKind::EndOfCombat);
        assert_eq!(
            crate::support::inspect::hand(&s, 0).len(),
            before + usize::from(second)
        );
    }
}

#[test]
fn history_tannuk_counts_resolutions_not_triggers() {
    use crate::support::game::move_from_library;

    let mut s = history_setup(&["Tannuk, Memorial Ensign"]);
    s.force_permanent_on_battlefield(0, "Tannuk, Memorial Ensign");
    let landfall = |s: &mut crate::support::game::Scenario| {
        move_from_library(s, 0, "Forest", ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
    };
    crate::support::play::play_land(&mut s, "Forest");
    crate::support::play::counter_stacked_ability(&mut s);
    assert_eq!(s.life(1), 20);
    let before = crate::support::inspect::hand(&s, 0).len();
    for (life, drawn) in [(19, 0), (18, 1), (17, 1)] {
        landfall(&mut s);
        settle(&mut s);
        assert_eq!(s.life(1), life);
        assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + drawn);
    }
    s.advance_to_active_step(1, StepKind::Main);
    landfall(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 16);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 1);
}

#[test]
fn history_tannuk_copies_share_the_exact_source_ordinal() {
    use crate::support::{
        game::{clear_summoning_sickness, move_from_library},
        inspect::{hand, offered_targets},
        play::{play_land, resolve_top},
    };
    use managym::state::game_object::Target;

    let mut s = history_setup(&["Tannuk, Memorial Ensign", "Echo, Perceptive Prodigy"]);
    let tannuk = s.force_permanent_on_battlefield(0, "Tannuk, Memorial Ensign");
    let echo = s.force_permanent_on_battlefield(0, "Echo, Perceptive Prodigy");
    clear_summoning_sickness(&mut s, echo);
    play_land(&mut s, "Forest");
    let target = Target::StackAbility(s.game().state.stack_objects.last().unwrap().id());
    activate(&mut s, echo, 0);
    assert!(offered_targets(&s).contains(&target));
    assert!(s.choose_target(target));
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.life(1), 19);
    assert_eq!(hand(&s, 0).len(), before);
    resolve_top(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(hand(&s, 0).len(), before + 1);

    // A replacement source with identical printed rules has its own ordinal.
    let old = card_of(&s, tannuk);
    move_card(&mut s, old, ZoneType::Exile);
    s.force_permanent_on_battlefield(0, "Tannuk, Memorial Ensign");
    for (life, drawn) in [(17, 1), (16, 2)] {
        move_from_library(&mut s, 0, "Forest", ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.life(1), life);
        assert_eq!(hand(&s, 0).len(), before + drawn);
    }
}

#[test]
fn history_terrasymbiosis_decline_then_accepts_actual_batch() {
    use crate::support::play::{choose, pass_until};
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            ability::{Effect, ObjectClause, ObjectSelector},
            card::ActivatedAbilityDefinition,
        },
    };

    let mut s = history_setup(&["Terrasymbiosis", "Hill Giant", "Doubling Season"]);
    let enchantment = s.force_permanent_on_battlefield(0, "Terrasymbiosis");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let object = card_of(&s, enchantment);
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::put_counters(
                ObjectSelector::each(ObjectClause::creature_you_control()),
                CounterKind::PlusOnePlusOne,
                1,
            )],
            ..Default::default()
        });
    let decline = |a: &Action| matches!(a, Action::Decline { .. });
    let pay = |a: &Action| matches!(a, Action::PayCost { .. });
    activate(&mut s, enchantment, 0);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let before = crate::support::inspect::hand(&s, 0).len();
    let _ = crate::support::play::command(&mut s, decline);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, decline);
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before);

    s.force_permanent_on_battlefield(0, "Doubling Season");
    activate(&mut s, enchantment, 0);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let _ = crate::support::play::command(&mut s, pay);
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 2);
    for creature in [ogre, giant] {
        assert_eq!(crate::support::inspect::counters(&s, creature), 3);
    }
    activate(&mut s, enchantment, 0);
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 2);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let before = crate::support::inspect::hand(&s, 0).len();
    activate(&mut s, enchantment, 0);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, pay);
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 2);
}

#[test]
fn history_terrasymbiosis_counts_own_creatures_entry_counters() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters, hand, permanent_named},
        play::{cast_card, choose, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = history_setup(&["Terrasymbiosis", "Mossborn Hydra", "Doubling Season"]);
    s.force_permanent_on_battlefield(0, "Terrasymbiosis");
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.advance_to_active_step(1, StepKind::Main);
    let hydra = force_new_card_in_hand(&mut s, 1, "Mossborn Hydra");
    s.set_player_mana_pool(1, "2G");
    cast_card(&mut s, hydra);
    crate::support::play::resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());

    s.advance_to_active_step(0, StepKind::Main);
    let before = hand(&s, 0).len();
    s.set_player_mana_pool(0, "2G");
    history_cast(&mut s, "Mossborn Hydra");
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(counters(&s, permanent_named(&s, "Mossborn Hydra")), 2);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
}

fn history_tapped_creatures_end_step(name: &str, expected_life: i32, expected_counters: [i32; 4]) {
    use managym::state::{
        ability::{Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
    };

    for (starts_qualified, stays_qualified) in [(false, true), (true, false), (true, true)] {
        let mut s = history_setup(&[name, "Hill Giant", "Wall of Stone"]);
        let source = s.force_permanent_on_battlefield(0, name);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
        let opponent = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let land = s.force_permanent_on_battlefield(0, "Mountain");
        for permanent in [ogre, opponent, land] {
            s.game_mut().state.permanents[permanent]
                .as_mut()
                .unwrap()
                .tapped = true;
        }
        s.game_mut().state.permanents[giant]
            .as_mut()
            .unwrap()
            .tapped = starts_qualified;
        let object = card_of(&s, giant);
        s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            effects: vec![if starts_qualified {
                Effect::untap(ObjectSelector::This)
            } else {
                Effect::tap(ObjectSelector::This)
            }],
            ..Default::default()
        }];

        s.advance_to_step(StepKind::End);
        assert_eq!(
            s.game().state.stack_objects.len(),
            usize::from(starts_qualified)
        );
        if starts_qualified != stays_qualified {
            activate(&mut s, giant, 0);
        }
        settle(&mut s);
        assert_eq!(tapped(&s, giant), stays_qualified);
        let resolves = starts_qualified && stays_qualified;
        assert_eq!(s.life(0), 20 + if resolves { expected_life } else { 0 });
        assert_eq!(
            [source, ogre, giant, wall].map(|id| counters_of(&s, id, CounterKind::PlusOnePlusOne)),
            if resolves { expected_counters } else { [0; 4] },
        );
        assert_eq!(counters_of(&s, opponent, CounterKind::PlusOnePlusOne), 0);
        assert_eq!(counters_of(&s, land, CounterKind::PlusOnePlusOne), 0);
    }
}

#[test]
fn history_flight_deck_coordinator_intervening_if() {
    history_tapped_creatures_end_step("Flight-Deck Coordinator", 2, [0, 0, 0, 0]);
}

#[test]
fn history_dawnstrike_vanguard_intervening_if() {
    history_tapped_creatures_end_step("Dawnstrike Vanguard", 0, [0, 1, 1, 1]);
}

#[test]
fn history_frontline_war_rager_intervening_if() {
    history_tapped_creatures_end_step("Frontline War-Rager", 0, [1, 0, 0, 0]);
}

#[test]
fn distinct_land_names_exact_english_names() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, pay_rest},
    };

    let mut s = five_color_unfunded_setup(&["Fungal Colossus", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Plains");
    s.force_permanent_on_battlefield(0, "Plains");
    let third = s.force_permanent_on_battlefield(0, "Plains");
    s.force_permanent_on_battlefield(1, "Swamp");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let colossus = force_new_card_in_hand(&mut s, 0, "Fungal Colossus");

    for rename in [false, true] {
        let mut fork = s.clone();
        if rename {
            until_end_of_turn(
                &mut fork,
                third,
                Modification::SetName("Other Plains".into()),
            );
        }
        fork.set_player_mana_pool(0, "6G");
        cast_card(&mut fork, colossus);
        pay_rest(&mut fork);
        assert_eq!(top_spell(&fork).spent.total(), if rename { 5 } else { 6 });
    }
}

#[test]
fn distinct_land_names_price_is_locked() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{top_spell, zone_of},
        play::{cast_card, command, pay_rest, tap_for_mana},
    };
    use managym::state::{
        ability::{Effect, PaymentCost},
        card::ActivatedAbilityDefinition,
        mana::Mana,
    };

    let mut s = five_color_unfunded_setup(&["Fungal Colossus", "Evolving Wilds"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let land = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    let object = card_of(&s, land);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![Effect::add_mana(Mana::parse("C"))],
        ..Default::default()
    }];
    let colossus = force_new_card_in_hand(&mut s, 0, "Fungal Colossus");

    s.allow_priority_floats();
    let mut early = s.clone();
    tap_for_mana(&mut early, land);
    early.set_player_mana_pool(0, "5G");
    cast_card(&mut early, colossus);
    pay_rest(&mut early);

    s.set_player_mana_pool(0, "3G");
    cast_card(&mut s, colossus);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::PassPriority { .. }
    )));
    let snapshot = s.snapshot();
    let (_, sacrifice) = command(&mut s, |a| {
        matches!(
            a,
            Action::ActivateAbility { permanent, ability_index: 0, .. }
                if *permanent == land
        )
    });
    pay_rest(&mut s);
    let end = s.snapshot();
    s.restore(&snapshot);
    s.game_mut().execute_semantic_command(&sacrifice).unwrap();
    pay_rest(&mut s);
    assert_eq!(s.snapshot().state_digest(), end.state_digest());

    for (case, cost) in [(&early, 6), (&s, 5)] {
        let spell = top_spell(case);
        assert_eq!(zone_of(case, object), Some(ZoneType::Graveyard));
        assert_eq!(spell.spent.total(), cost);
        assert_eq!(
            case.game().state[spell.object].mana_value_with_x(spell.x),
            7
        );
    }
}

#[test]
fn distinct_land_names_scroll_counts_effective_names() {
    use crate::support::{inspect::hand, play::pay_rest};
    use managym::{cards::content_pack::default_content_pack, state::game_object::CopiableValues};

    let mut s = five_color_unfunded_setup(&["All-Fates Scroll"]);
    let scroll = s.force_permanent_on_battlefield(0, "All-Fates Scroll");
    let plains = s.force_permanent_on_battlefield(0, "Plains");
    s.force_permanent_on_battlefield(0, "Plains");
    let island = s.force_permanent_on_battlefield(0, "Island");
    s.force_permanent_on_battlefield(1, "Swamp");
    let copy = &s.game().state[card_of(&s, plains)];
    let values = std::sync::Arc::new(CopiableValues {
        definition_id: copy.definition_id.catalog_id(),
        definition: default_content_pack().object_row(copy),
        faces: None,
        copy_overrides_faces: false,
        copy: None,
    });
    for (copy_plains, rename, drawn) in [(false, false, 2), (true, false, 1), (true, true, 2)] {
        let mut fork = s.clone();
        if copy_plains {
            until_end_of_turn(&mut fork, island, Modification::Copy(values.clone()));
        }
        if rename {
            until_end_of_turn(
                &mut fork,
                island,
                Modification::SetName("Other Plains".into()),
            );
        }
        fork.set_player_mana_pool(0, "7");
        activate(&mut fork, scroll, 1);
        pay_rest(&mut fork);
        settle(&mut fork);
        assert_eq!(hand(&fork, 0).len(), drawn);
    }
}

#[test]
fn distinct_land_names_scroll_reads_at_resolution() {
    use crate::support::{
        inspect::{hand, library_card, zone_of},
        play::{pass_until, pay_rest},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&["All-Fates Scroll", "Evolving Wilds"]);
    let scroll = s.force_permanent_on_battlefield(0, "All-Fates Scroll");
    let scroll_card = card_of(&s, scroll);
    let wilds = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    s.force_permanent_on_battlefield(0, "Plains");
    s.set_player_mana_pool(0, "7");
    activate(&mut s, scroll, 1);
    pay_rest(&mut s);
    assert_eq!(zone_of(&s, scroll_card), Some(ZoneType::Graveyard));
    assert!(hand(&s, 0).is_empty());

    activate(&mut s, wilds, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    for (name, drawn) in [("Plains", 1), ("Forest", 2)] {
        let card = library_card(&s, 0, name);
        let mut fork = fork_selecting(&s, card);
        settle(&mut fork);
        assert_eq!(hand(&fork, 0).len(), drawn);
    }
}

#[test]
fn distinct_land_names_scroll_mana_is_one_color_of_choice() {
    use crate::support::play::{choose, choose_mode};
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["All-Fates Scroll"]);
    let scroll = s.force_permanent_on_battlefield(0, "All-Fates Scroll");
    s.allow_priority_floats();
    choose(&mut s, |action| {
        matches!(
            action,
            Action::TapForMana { permanent, .. }
                | Action::ActivateAbility { permanent, ability_index: 0, .. }
                if *permanent == scroll
        )
    });
    for (index, color) in ["W", "U", "B", "R", "G"].into_iter().enumerate() {
        let mut fork = s.clone();
        choose_mode(&mut fork, index);
        assert!(tapped(&fork, scroll));
        assert_eq!(fork.game().state.players[0].mana_pool, Mana::parse(color));
        assert!(fork.game().state.stack_objects.is_empty());
    }
}

#[test]
fn composition_beyond_the_quiet_exiles_the_union_simultaneously() {
    use crate::support::{
        game::inject_ability,
        inspect::zone_of,
        play::{cast, pay_rest},
    };
    use managym::state::ability::{Ability, Effect, TriggerCondition, TriggerSubject};
    use managym::state::predicate::CardPredicate;

    let mut s = five_color_unfunded_setup(&[
        "Beyond the Quiet",
        "Gray Ogre",
        "Lumen-Class Frigate",
        "Galvanizing Sawship",
        "All-Fates Scroll",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let frigate = s.force_permanent_on_battlefield(1, "Lumen-Class Frigate");
    let sawship = s.force_permanent_on_battlefield(0, "Galvanizing Sawship");
    let artifact = s.force_permanent_on_battlefield(1, "All-Fates Scroll");
    set_counters(&mut s, frigate, CounterKind::Charge, 12);
    assert!(s.game().characteristics(frigate).types.is_creature());
    assert!(!s.game().characteristics(sawship).types.is_creature());
    let moved = [ogre, frigate, sawship].map(|p| card_of(&s, p));
    let survivor = card_of(&s, artifact);

    // Each watcher sees both other departures from the pre-move battlefield,
    // regardless of which object appears first in the selection.
    for object in moved {
        inject_ability(
            &mut s,
            object,
            Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::matching(
                        managym::state::ability::Actor::AnyPlayer,
                        CardPredicate::default(),
                        true,
                    ),
                    to: Some(ZoneType::Exile),
                },
                intervening_if: None,
                program: vec![Effect::gain_life(1)].into(),
            },
        );
    }
    s.set_player_mana_pool(0, "3WW");
    cast(&mut s, "Beyond the Quiet");
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(moved.map(|id| zone_of(&s, id)), [Some(ZoneType::Exile); 3]);
    assert_eq!(zone_of(&s, survivor), Some(ZoneType::Battlefield));
    s.assert_zone_size(0, ZoneType::Exile, 2);
    s.assert_zone_size(1, ZoneType::Exile, 1);
    s.assert_life(0, 24);
    s.assert_life(1, 22);
}

#[test]
fn composition_honor_illegal_target_stops_draw() {
    use crate::support::{
        inspect::{hand, zone_of},
        play::{cast, pay_rest},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&["Honor", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let target = card_of(&s, ogre);
    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Honor");
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    let mut legal = s.clone();
    settle(&mut legal);
    assert_eq!(hand(&legal, 0).len(), 1);
    assert_eq!(counters_of(&legal, ogre, CounterKind::PlusOnePlusOne), 1);

    let mut prevented = s.clone();
    let object = card_of(&prevented, ogre);
    prevented.game_mut().state[object].replacement_effects =
        vec![managym::state::card::ReplacementEffect::ModifyCounters {
            controlled_by: managym::state::ability::Actor::You,
            effects_only: false,
            kind: Some(CounterKind::PlusOnePlusOne),
            predicate: managym::state::predicate::CardPredicate::creature(),
            multiplier: 0,
            additional: 0,
            who: managym::state::ability::Actor::AnyPlayer,
        }];
    settle(&mut prevented);
    assert_eq!(hand(&prevented, 0).len(), 1);
    assert_eq!(
        counters_of(&prevented, ogre, CounterKind::PlusOnePlusOne),
        0
    );

    move_card(&mut s, target, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Graveyard));
    assert!(hand(&s, 0).is_empty());
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn composition_radiant_strike_illegal_target_stops_lifegain() {
    use crate::support::{
        inspect::{offered_targets, zone_of},
        play::{cast, pay_rest},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
        card::Keywords,
        game_object::Target,
    };

    let mut s = five_color_unfunded_setup(&[
        "Radiant Strike",
        "Gray Ogre",
        "Hill Giant",
        "All-Fates Scroll",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let artifact = s.force_permanent_on_battlefield(0, "All-Fates Scroll");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.game_mut().state[ogre_card].activated_abilities = vec![ActivatedAbilityDefinition {
        effects: vec![Effect::untap(ObjectSelector::This)],
        ..Default::default()
    }];
    until_end_of_turn(
        &mut s,
        artifact,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    s.set_player_mana_pool(0, "3W");
    cast(&mut s, "Radiant Strike");
    let offers = offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(ogre)));
    assert!(offers.contains(&Target::Permanent(artifact)));
    assert!(!offers.contains(&Target::Permanent(giant)));

    let mut legal = s.clone();
    assert!(legal.choose_target(Target::Permanent(artifact)));
    pay_rest(&mut legal);
    settle(&mut legal);
    assert_eq!(
        zone_of(&legal, card_of(&s, artifact)),
        Some(ZoneType::Battlefield)
    );
    legal.assert_life(0, 23);

    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    activate(&mut s, ogre, 0);
    settle(&mut s);
    assert!(!tapped(&s, ogre));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
    s.assert_life(0, 20);
}

#[test]
fn composition_starfighter_pilot_surveils_once_on_a_station_payment() {
    use crate::support::cards::assert_surveil_one;

    let mut s =
        five_color_unfunded_setup(&["Starfighter Pilot", "Lumen-Class Frigate", "Gray Ogre"]);
    let pilot = s.force_permanent_on_battlefield(0, "Starfighter Pilot");
    let ship = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
    let alternate = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, ship, 0);
    let card = card_of(&s, pilot);
    select_card(&mut s, card);
    assert_surveil_one(&mut s);
    assert!(tapped(&s, pilot));
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 2);
    activate(&mut s, ship, 0);
    assert!(!offered_cards(&s).contains(&card));
    let other = card_of(&s, alternate);
    assert_eq!(offered_cards(&s), [other]);
    select_card(&mut s, other);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 5);
}

#[test]
fn composition_exosuit_savior_can_decline_or_return_to_owner() {
    use crate::support::{
        inspect::{hand, offered_targets, zone_of},
        play::{cast, choose, enter_until_target, pay_rest},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&["Exosuit Savior", "Gray Ogre", "Act of Treason"]);
    let stolen = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let opponent_land = s.force_permanent_on_battlefield(1, "Mountain");
    let stolen_card = card_of(&s, stolen);
    s.set_player_mana_pool(0, "4RW");
    cast(&mut s, "Act of Treason");
    assert!(s.choose_target(Target::Permanent(stolen)));
    pay_rest(&mut s);
    settle(&mut s);

    enter_until_target(&mut s, "Exosuit Savior");
    assert_eq!(offered_targets(&s), [Target::Permanent(stolen)]);
    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    settle(&mut declined);
    assert_eq!(zone_of(&declined, stolen_card), Some(ZoneType::Battlefield));
    assert!(s.choose_target(Target::Permanent(stolen)));
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), 1);
    assert_eq!(zone_of(&s, stolen_card), Some(ZoneType::Hand));
    assert!(s.game().state.permanents[opponent_land].is_some());
}

#[test]
fn composition_dual_sun_adepts_pumps_twice_then_expires() {
    use crate::support::{game::combat_priority_setup, play::pay_rest};

    let mut s = combat_priority_setup(&["Dual-Sun Adepts", "Gray Ogre", "Hill Giant"]);
    let adepts = s.force_permanent_on_battlefield(0, "Dual-Sun Adepts");
    let friend = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "10");
    for n in 1..=2 {
        activate(&mut s, adepts, 0);
        pay_rest(&mut s);
        settle(&mut s);
        assert_eq!(s.game().characteristics(adepts).pt(), (2 + n, 2 + n));
        assert_eq!(s.game().characteristics(friend).pt(), (2 + n, 2 + n));
        assert_eq!(s.game().characteristics(enemy).pt(), (3, 3));
    }
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(adepts).pt(), (2, 2));
    assert_eq!(s.game().characteristics(friend).pt(), (2, 2));
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::zone_of,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = combat_priority_setup(&["Dual-Sun Adepts", "Hill Giant"]);
    let adepts = s.force_permanent_on_battlefield(0, "Dual-Sun Adepts");
    let enemy = s.force_permanent_on_battlefield(1, "Hill Giant");
    let attacker = card_of(&s, adepts);
    let blocker = card_of(&s, enemy);
    clear_summoning_sickness(&mut s, adepts);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, adepts);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_to_step(StepKind::EndOfCombat);
    // The 2/2 marks two first-strike damage, then trades with the 3/3.
    assert_eq!(zone_of(&s, attacker), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, blocker), Some(ZoneType::Graveyard));
    s.assert_life(1, 20);
}

#[test]
fn composition_reroute_systems_modes_keep_their_targets() {
    use crate::support::{
        inspect::{offered_targets, zone_of},
        play::{cast, choose_mode, pay_rest},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&[
        "Reroute Systems",
        "Gray Ogre",
        "Hill Giant",
        "All-Fates Scroll",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let artifact = s.force_permanent_on_battlefield(0, "All-Fates Scroll");
    let ogre_card = card_of(&s, ogre);
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Reroute Systems");

    let mut protect = s.clone();
    choose_mode(&mut protect, 0);
    assert!(offered_targets(&protect).contains(&Target::Permanent(artifact)));
    assert!(protect.choose_target(Target::Permanent(giant)));
    pay_rest(&mut protect);
    settle(&mut protect);
    assert!(protect
        .game()
        .characteristics(giant)
        .keywords
        .has(Keyword::Indestructible));

    choose_mode(&mut s, 1);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
}

#[test]
fn composition_artifact_payoffs_follow_the_last_controlled_artifact() {
    let mut s = five_color_unfunded_setup(&[
        "Cloudsculpt Technician",
        "Gravblade Heavy",
        "All-Fates Scroll",
        "Hullcarver",
    ]);
    let technician = s.force_permanent_on_battlefield(0, "Cloudsculpt Technician");
    let heavy = s.force_permanent_on_battlefield(0, "Gravblade Heavy");
    s.force_permanent_on_battlefield(1, "All-Fates Scroll");
    let check = |s: &crate::support::game::Scenario, bonus| {
        assert_eq!(s.game().characteristics(technician).pt(), (1 + bonus, 4));
        let face = s.game().characteristics(heavy);
        assert_eq!(face.pt(), (3 + bonus, 4));
        assert_eq!(face.keywords.has(Keyword::Deathtouch), bonus == 1);
    };

    check(&s, 0);
    let scroll = s.force_permanent_on_battlefield(0, "All-Fates Scroll");
    check(&s, 1);
    let carver = s.force_permanent_on_battlefield(0, "Hullcarver");
    check(&s, 1);
    for (id, bonus) in [(scroll, 1), (carver, 0)] {
        let card = card_of(&s, id);
        move_card(&mut s, card, ZoneType::Graveyard);
        check(&s, bonus);
    }
}

#[test]
fn composition_illvoi_galeblade_flashes_in_and_sacrifices_to_draw() {
    use crate::support::{
        inspect::{hand, permanent_named, zone_of},
        play::{cast, pay_rest},
    };

    let mut s = five_color_unfunded_setup(&["Illvoi Galeblade"]);
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Illvoi Galeblade");
    pay_rest(&mut s);
    settle(&mut s);
    let bird = permanent_named(&s, "Illvoi Galeblade");
    let card = card_of(&s, bird);
    assert!(s.game().characteristics(bird).keywords.has(Keyword::Flying));
    s.pass_priority();
    activate(&mut s, bird, 0);
    pay_rest(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert!(hand(&s, 0).is_empty());
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn composition_mechan_navigator_loots_once_on_a_station_payment() {
    use crate::support::{
        cards::assert_draw_then_discard,
        game::move_to_hand,
        inspect::{library_top, now},
    };
    let mut s = five_color_unfunded_setup(&[
        "Mechan Navigator",
        "Lumen-Class Frigate",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let navigator = s.force_permanent_on_battlefield(0, "Mechan Navigator");
    let ship = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
    let backup = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let before = move_to_hand(&mut s, "Hill Giant");
    let drawn = library_top(&s, 0);
    activate(&mut s, ship, 0);
    let contributor = card_of(&s, navigator);
    select_card(&mut s, contributor);
    assert_draw_then_discard(&mut s, before, drawn);
    let discard = now(&s, before);
    select_card(&mut s, discard);
    settle(&mut s);
    assert!(tapped(&s, navigator));
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 2);
    activate(&mut s, ship, 0);
    let other = card_of(&s, backup);
    assert_eq!(offered_cards(&s), [other]);
    select_card(&mut s, other);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
}

#[test]
fn composition_gravkill_offers_each_creature_or_spacecraft_once() {
    use crate::support::{
        inspect::{offered_targets, zone_of},
        play::{cast, pay_rest},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&[
        "Gravkill",
        "Gray Ogre",
        "Lumen-Class Frigate",
        "Galvanizing Sawship",
        "All-Fates Scroll",
    ]);
    let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let both = s.force_permanent_on_battlefield(1, "Lumen-Class Frigate");
    let ship = s.force_permanent_on_battlefield(1, "Galvanizing Sawship");
    s.force_permanent_on_battlefield(1, "All-Fates Scroll");
    set_counters(&mut s, both, CounterKind::Charge, 12);
    s.set_player_mana_pool(0, "3B");
    cast(&mut s, "Gravkill");
    let offers = offered_targets(&s);
    assert_eq!(offers.len(), 3);
    for id in [creature, both, ship] {
        assert!(offers.contains(&Target::Permanent(id)));
    }
    let card = card_of(&s, ship);
    assert!(s.choose_target(Target::Permanent(ship)));
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn composition_gravpack_monoist_creates_one_tapped_robot_only_when_it_dies() {
    use crate::support::{
        inspect::zone_of,
        play::{cast, pay_rest},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&["Gravpack Monoist", "Gravkill", "Lightning Bolt"]);
    let monoist = s.force_permanent_on_battlefield(0, "Gravpack Monoist");
    let card = card_of(&s, monoist);
    for (spell, mana, destination) in [
        ("Gravkill", "3B", ZoneType::Exile),
        ("Lightning Bolt", "R", ZoneType::Graveyard),
    ] {
        let mut branch = s.clone();
        branch.set_player_mana_pool(0, mana);
        cast(&mut branch, spell);
        assert!(branch.choose_target(Target::Permanent(monoist)));
        pay_rest(&mut branch);
        settle(&mut branch);
        assert_eq!(zone_of(&branch, card), Some(destination));
        if destination == ZoneType::Graveyard {
            branch.assert_zone_size(0, ZoneType::Battlefield, 1);
            let objects = branch
                .game()
                .state
                .zones
                .zone_objects(ZoneType::Battlefield, PlayerId(0));
            let robot = branch.game().state.permanent_of(objects[0]).unwrap();
            assert!(tapped(&branch, robot));
            let face = branch.game().characteristics(robot);
            assert_eq!(face.pt(), (2, 2));
            assert!(face.types.is_creature());
            assert!(face.types.is_artifact());
            assert!(face.subtypes.iter().any(|subtype| subtype == "Robot"));
        } else {
            branch.assert_zone_size(0, ZoneType::Battlefield, 0);
        }
    }
}

#[test]
fn composition_hullcarver_needs_to_deal_damage_for_deathtouch() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup},
        inspect::zone_of,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = combat_priority_setup(&["Hullcarver", "Hill Giant"]);
    let carver = s.force_permanent_on_battlefield(0, "Hullcarver");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let blocker = card_of(&s, giant);
    clear_summoning_sickness(&mut s, carver);
    for expected in [ZoneType::Graveyard, ZoneType::Battlefield] {
        let mut branch = s.clone();
        if expected == ZoneType::Battlefield {
            set_counters(&mut branch, giant, CounterKind::Shield, 1);
        }
        branch.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut branch, carver);
        pass_until(&mut branch, ActionSpaceKind::DeclareBlocker);
        branch.declare_block();
        branch.advance_to_step(StepKind::EndOfCombat);
        assert_eq!(zone_of(&branch, blocker), Some(expected));
        if expected == ZoneType::Battlefield {
            assert_eq!(counters_of(&branch, giant, CounterKind::Shield), 0);
        }
    }
}

#[test]
fn composition_monoist_sentry_blocks_but_cannot_attack() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup},
        inspect::zone_of,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = combat_priority_setup(&["Monoist Sentry", "Gray Ogre", "Hill Giant"]);
    let sentry = s.force_permanent_on_battlefield(0, "Monoist Sentry");
    let friendly_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Hill Giant");
    let attacker = card_of(&s, enemy);
    for id in [sentry, friendly_ogre, enemy] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(
        s.action_space().actions.iter().any(|a| matches!(a,
        Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == friendly_ogre))
    );
    s.decline_attack();
    assert_ne!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, enemy);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    if has_action(&s, |a| {
        matches!(a,
            Action::DeclareBlocker { blocker, attacker: None, .. } if *blocker == friendly_ogre
        )
    }) {
        s.decline_block();
    }
    crate::support::play::choose(&mut s, |a| {
        matches!(a,
        Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == sentry)
    });
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(zone_of(&s, attacker), Some(ZoneType::Graveyard));
    s.assert_life(0, 20);
}

#[test]
fn composition_drill_too_deep_can_charge_or_destroy_the_same_spacecraft() {
    use crate::support::{
        inspect::{offered_targets, zone_of},
        play::{cast, choose_mode, pay_rest},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&[
        "Drill Too Deep",
        "Atmospheric Greenhouse",
        "Galvanizing Sawship",
        "Uthros, Titanic Godcore",
    ]);
    let greenhouse = s.force_permanent_on_battlefield(0, "Atmospheric Greenhouse");
    let enemy = s.force_permanent_on_battlefield(1, "Galvanizing Sawship");
    let planet = s.force_permanent_on_battlefield(0, "Uthros, Titanic Godcore");
    let card = card_of(&s, greenhouse);
    set_counters(&mut s, greenhouse, CounterKind::Charge, 3);
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Drill Too Deep");
    let mut charge = s.clone();
    choose_mode(&mut charge, 0);
    let offers = offered_targets(&charge);
    assert_eq!(offers.len(), 2);
    assert!(offers.contains(&Target::Permanent(planet)));
    assert!(charge.choose_target(Target::Permanent(greenhouse)));
    pay_rest(&mut charge);
    settle(&mut charge);
    assert_eq!(counters_of(&charge, greenhouse, CounterKind::Charge), 8);
    assert!(charge
        .game()
        .characteristics(greenhouse)
        .types
        .is_creature());

    choose_mode(&mut s, 1);
    let offers = offered_targets(&s);
    assert_eq!(offers.len(), 2);
    assert!(offers.contains(&Target::Permanent(enemy)));
    assert!(s.choose_target(Target::Permanent(greenhouse)));
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn composition_shattered_wings_illegal_target_stops_surveil() {
    use crate::support::{
        cards::assert_surveil_one,
        inspect::{library_top, offered_targets, zone_of},
        play::{cast, pay_rest},
    };
    use managym::state::{card::Keywords, game_object::Target};

    let mut s = five_color_unfunded_setup(&[
        "Shattered Wings",
        "All-Fates Scroll",
        "Cloudsculpt Technician",
        "Terrasymbiosis",
        "Gray Ogre",
    ]);
    let artifact = s.force_permanent_on_battlefield(0, "All-Fates Scroll");
    let flyer = s.force_permanent_on_battlefield(1, "Cloudsculpt Technician");
    let enchantment = s.force_permanent_on_battlefield(1, "Terrasymbiosis");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        artifact,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    s.set_player_mana_pool(0, "2G");
    cast(&mut s, "Shattered Wings");
    let offers = offered_targets(&s);
    assert_eq!(offers.len(), 3);
    assert!(offers.contains(&Target::Permanent(enchantment)));

    let mut legal = s.clone();
    assert!(legal.choose_target(Target::Permanent(artifact)));
    pay_rest(&mut legal);
    assert_surveil_one(&mut legal);
    assert_eq!(
        zone_of(&legal, card_of(&s, artifact)),
        Some(ZoneType::Battlefield)
    );

    assert!(s.choose_target(Target::Permanent(flyer)));
    pay_rest(&mut s);
    let top = library_top(&s, 0);
    let card = card_of(&s, flyer);
    move_card(&mut s, card, ZoneType::Exile);
    s.pass_priority();
    s.pass_priority();
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.suspended_decision.is_none());
    assert_eq!(library_top(&s, 0), top);
}

/// Quantum Riddler on the battlefield, with `held` cards in its controller's
/// hand and its enter trigger resolved.
fn riddler_position(riddlers: usize, held: usize) -> crate::support::game::Scenario {
    use crate::support::game::force_new_card_in_hand;
    let mut s = five_color_unfunded_setup(&["Quantum Riddler", "Gray Ogre", "Bard, King of Dale"]);
    for _ in 0..riddlers {
        s.force_permanent_on_battlefield(0, "Quantum Riddler");
    }
    s.game_mut().scenario_clear_hand(PlayerId(0));
    for _ in 0..held {
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    }
    s
}

/// CR 121.2a: Quantum Riddler replaces the whole instruction, so drawing two
/// draws three, not four. The hand is read as the instruction is carried out.
#[test]
fn draw_instruction_riddler_adds_one_card_to_the_whole_draw() {
    use crate::support::inspect::hand;
    for (riddlers, held, drawn, expected) in [
        (1, 0, 1, 2),
        (1, 1, 2, 3),
        (1, 2, 2, 2),
        (1, 0, 0, 0),
        (2, 1, 1, 3),
    ] {
        let mut s = riddler_position(riddlers, held);
        s.game_mut().draw_cards(PlayerId(0), drawn);
        assert_eq!(
            hand(&s, 0).len(),
            held + expected,
            "riddlers={riddlers} held={held} drawn={drawn}"
        );
    }
}

/// Only its controller's draws are replaced.
#[test]
fn draw_instruction_riddler_ignores_the_opponents_draws() {
    use crate::support::inspect::hand;
    let mut s = riddler_position(1, 0);
    s.game_mut().scenario_clear_hand(PlayerId(1));
    s.game_mut().draw_cards(PlayerId(1), 2);
    assert_eq!(hand(&s, 1).len(), 2);
}

/// CR 616.1g, 614.5: Riddler modifies the instruction, then Bard replaces
/// each of those draws with two. The draws Bard makes are part of an event
/// Riddler already modified, so it does not apply to them again, and nobody
/// orders anything.
#[test]
fn draw_instruction_riddler_applies_once_under_a_per_card_doubler() {
    use crate::support::inspect::hand;
    // Riddler adds one card, then Bard doubles each. Two drawn is the
    // ruling's own case.
    for (drawn, expected) in [(1, 4), (2, 6)] {
        let mut s = riddler_position(1, 0);
        s.force_permanent_on_battlefield(0, "Bard, King of Dale");
        s.game_mut().draw_cards(PlayerId(0), drawn);
        assert_eq!(hand(&s, 0).len(), expected, "drawn={drawn}");
    }
}

/// The ruling-level interaction with warp: cast for {1}{U} from a hand holding
/// nothing else, the enter trigger draws two.
#[test]
fn warp_riddler_enters_an_empty_hand_and_draws_two() {
    use crate::support::{game::force_new_card_in_hand, inspect::hand};
    let mut s = riddler_position(0, 0);
    s.set_player_mana_pool(0, "UU");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let riddler = force_new_card_in_hand(&mut s, 0, "Quantum Riddler");
    cast_printed_warp(&mut s, riddler);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
}

/// The turn-based draw (CR 504.1) is an instruction too.
#[test]
fn draw_instruction_riddler_replaces_the_draw_step() {
    use crate::support::inspect::hand;
    let mut s = riddler_position(1, 0);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(hand(&s, 0).len(), 0);
    s.advance_to_active_step(0, StepKind::Draw);
    assert_eq!(hand(&s, 0).len(), 2);
}

// The Warp cohort: each card's own text, then the two keyword predicates.

use crate::support::{
    game::{five_color_setup, force_new_card_in_hand, Scenario},
    inspect::{hand, keywords, offered_targets, top_spell, zone_of},
    play::{cast_card, castable, choose, choose_mode, enter_and_settle, enter_until_target},
};
use managym::state::{game_object::Target, permission::PlayKeyword};

fn cohort(names: &[&str]) -> Scenario {
    let mut s = five_color_setup(names);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s
}

fn on_board(s: &mut Scenario, name: &str) -> managym::state::game_object::PermanentId {
    s.force_permanent_on_battlefield(0, name)
}

/// Resolve a spell cast from hand and return the card as it now is.
fn resolve_cast(s: &mut Scenario) -> managym::state::game_object::ObjectId {
    let spell = top_spell(s).object;
    settle(s);
    s.game().state.zones.successor(spell).unwrap()
}

/// CR 702.185a: every Warp card is offered for its printed warp cost, is
/// exiled at the next end step, and is then castable only without warp.
#[test]
fn warp_each_second_cohort_card_pays_its_cost_and_returns_from_exile() {
    for (name, cost) in [
        ("All-Fates Stalker", 2),
        ("Anticausal Vestige", 4),
        ("Codecracker Hound", 3),
        ("Drix Fatemaker", 2),
        ("Exalted Sunborn", 2),
        ("Haliya, Guided by Light", 1),
        ("Loading Zone", 1),
        ("Mechanozoa", 3),
        ("Memorial Team Leader", 2),
        ("Mightform Harmonizer", 3),
        ("Perigee Beckoner", 2),
        ("Pinnacle Emissary", 1),
        ("Possibility Technician", 2),
        ("Rayblade Trooper", 2),
        ("Starbreach Whale", 2),
        ("Starfield Shepherd", 2),
        ("Starfield Vocalist", 2),
        ("Starwinder", 4),
        ("Susurian Voidborn", 1),
        ("Weftstalker Ardent", 1),
    ] {
        let mut s = cohort(&[name]);
        let card = force_new_card_in_hand(&mut s, 0, name);
        cast_printed_warp(&mut s, card);
        assert_eq!(top_spell(&s).spent.total(), cost, "{name}");
        assert!(
            top_spell(&s).spent.was_cast_with(PlayKeyword::Warp),
            "{name}"
        );
        let entered = resolve_cast(&mut s);
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        let exiled = s.game().state.zones.successor(entered).unwrap();
        assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile), "{name}");
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
        assert!(castable(&mut s, exiled), "{name}");
        // Warp applies from hand only, so exile offers the printed cost.
        assert!(
            !has_action(&s, |a| matches!(a, Action::CastSpell {
                object, route: Some(managym::flow::cast_permission::PlayRoute::SelfCard(_)), ..
            } if *object == exiled)),
            "{name}"
        );
    }
}

#[test]
fn warp_anticausal_vestige_draws_then_offers_permanents_within_the_land_count() {
    let mut s = cohort(&["Anticausal Vestige", "Gray Ogre", "Hill Giant", "Forest"]);
    for _ in 0..3 {
        on_board(&mut s, "Forest");
    }
    let vestige = on_board(&mut s, "Anticausal Vestige");
    let vestige = card_of(&s, vestige);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    let before = hand(&s, 0).len();
    move_card(&mut s, vestige, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    assert_eq!(hand(&s, 0).len(), before + 1, "draws before choosing");
    let offered = offered_cards(&s);
    assert!(offered.contains(&ogre), "{offered:?}");
    assert!(!offered.contains(&giant), "mana value four, three lands");
    select_card(&mut s, ogre);
    settle(&mut s);
    let ogre = s.game().state.zones.successor(ogre).unwrap();
    let ogre = s.game().state.permanent_of(ogre).unwrap();
    assert!(tapped(&s, ogre));
}

#[test]
fn warp_drix_fatemaker_counter_grants_trample() {
    let mut s = cohort(&["Drix Fatemaker", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    enter_until_target(&mut s, "Drix Fatemaker");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Trample));
}

/// Pinnacle Emissary's Drone is made before the artifact spell resolves, and
/// Exalted Sunborn doubles it.
#[test]
fn warp_pinnacle_emissary_drones_are_doubled_by_exalted_sunborn() {
    let mut s = cohort(&["Pinnacle Emissary", "Exalted Sunborn", "All-Fates Scroll"]);
    on_board(&mut s, "Pinnacle Emissary");
    on_board(&mut s, "Exalted Sunborn");
    let scroll = force_new_card_in_hand(&mut s, 0, "All-Fates Scroll");
    cast_card(&mut s, scroll);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.battlefield_permanents_named(0, "Drone Token").len(), 2);
    assert_eq!(zone_of(&s, scroll), Some(ZoneType::Stack));
}

#[test]
fn warp_haliya_draws_after_three_life_from_entries() {
    for entries in [2, 3] {
        let mut s = cohort(&["Haliya, Guided by Light", "Gray Ogre"]);
        on_board(&mut s, "Haliya, Guided by Light");
        for _ in 0..entries {
            enter_and_settle(&mut s, "Gray Ogre");
        }
        s.assert_life(0, 20 + entries);
        let before = hand(&s, 0).len();
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + usize::from(entries >= 3));
    }
}

/// Loading Zone doubles every kind of counter on creatures and Spacecraft,
/// and two of them make four times as many.
#[test]
fn warp_loading_zone_doubles_counters_on_creatures_and_spacecraft() {
    for zones in [1, 2] {
        let mut s = cohort(&["Loading Zone", "Drix Fatemaker", "Gray Ogre"]);
        for _ in 0..zones {
            on_board(&mut s, "Loading Zone");
        }
        let ogre = on_board(&mut s, "Gray Ogre");
        enter_until_target(&mut s, "Drix Fatemaker");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(
            counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
            1 << zones
        );
    }
    let mut s = cohort(&["Loading Zone", "Lumen-Class Frigate", "Gray Ogre"]);
    on_board(&mut s, "Loading Zone");
    let frigate = on_board(&mut s, "Lumen-Class Frigate");
    let ogre = on_board(&mut s, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    activate(&mut s, frigate, 0);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(counters_of(&s, frigate, CounterKind::Charge), 4);
}

#[test]
fn warp_mechanozoa_taps_and_stuns_an_opposing_creature() {
    let mut s = cohort(&["Mechanozoa", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_and_settle(&mut s, "Mechanozoa");
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
}

/// Doubling a negative power lowers it (CR 701.10b).
#[test]
fn warp_mightform_harmonizer_doubles_power_in_either_direction() {
    for (shrink, expected) in [(0, 4), (-3, -2)] {
        let mut s = cohort(&["Mightform Harmonizer", "Gray Ogre", "Forest"]);
        on_board(&mut s, "Mightform Harmonizer");
        let ogre = on_board(&mut s, "Gray Ogre");
        until_end_of_turn(&mut s, ogre, Modification::pump(shrink, 0));
        enter_until_target(&mut s, "Forest");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).power, expected);
    }
}

#[test]
fn warp_perigee_beckoner_returns_the_pumped_creature_tapped() {
    let mut s = cohort(&["Perigee Beckoner", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    let card = card_of(&s, ogre);
    enter_until_target(&mut s, "Perigee Beckoner");
    assert!(
        !offered_targets(&s)
            .iter()
            .any(|target| *target != Target::Permanent(ogre)),
        "only another creature"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 4);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    let returned = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(tapped(&s, returned));
}

/// The permission outlives the Technician, and each use checks for a Kavu.
#[test]
fn warp_possibility_technician_play_needs_a_kavu() {
    let mut s = cohort(&[
        "Possibility Technician",
        "Memorial Team Leader",
        "Gray Ogre",
    ]);
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    let technician = enter_and_settle(&mut s, "Possibility Technician");
    let exiled = s.game().state.zones.successor(top).unwrap();
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    assert!(castable(&mut s, exiled));
    move_and_settle(&mut s, technician, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    assert!(!castable(&mut s, exiled), "no Kavu");
    on_board(&mut s, "Memorial Team Leader");
    assert!(castable(&mut s, exiled));
}

#[test]
fn warp_starbreach_whale_surveils_two() {
    let mut s = cohort(&["Starbreach Whale", "Gray Ogre", "Hill Giant"]);
    pin_top(&mut s, &["Gray Ogre", "Hill Giant"]);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    enter_until_decision(&mut s, "Starbreach Whale");
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard);
}

fn enter_until_decision(s: &mut Scenario, name: &str) {
    let card = crate::support::inspect::library_card(s, 0, name);
    move_card(s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..6 {
        if !offered_cards(s).is_empty() {
            return;
        }
        s.pass_priority();
    }
    panic!("no card choice");
}

/// "A permanent entering" includes the Vocalist itself, and each extra
/// Vocalist adds one more trigger.
#[test]
fn warp_starfield_vocalist_repeats_entry_triggers() {
    for vocalists in [1, 2] {
        let mut s = cohort(&["Starfield Vocalist", "Weftstalker Ardent", "Gray Ogre"]);
        on_board(&mut s, "Weftstalker Ardent");
        for entered in 0..vocalists {
            enter_and_settle(&mut s, "Starfield Vocalist");
            // The first Vocalist doubles its own entry.
            let expected = [2, 5][entered];
            s.assert_life(1, 20 - expected);
        }
        let before = s.life(1);
        enter_and_settle(&mut s, "Gray Ogre");
        s.assert_life(1, before - 1 - vocalists as i32);
    }
}

#[test]
fn warp_starwinder_may_draw_the_combat_damage() {
    for take in [true, false] {
        let mut s = cohort(&["Starwinder", "Gray Ogre"]);
        on_board(&mut s, "Starwinder");
        let ogre = on_board(&mut s, "Gray Ogre");
        crate::support::game::clear_summoning_sickness(&mut s, ogre);
        for _ in 0..4 {
            if s.action_space().kind == managym::agent::action::ActionSpaceKind::DeclareAttacker {
                break;
            }
            s.pass_priority();
        }
        crate::support::play::attack_with(&mut s, ogre);
        for _ in 0..8 {
            if s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
                break;
            }
            s.pass_priority();
        }
        let before = hand(&s, 0).len();
        choose_mode(&mut s, usize::from(!take));
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + if take { 2 } else { 0 });
    }
}

/// The exile lasts while the Stalker stays; if it leaves before its trigger
/// resolves, nothing is exiled.
#[test]
fn warp_all_fates_stalker_exiles_only_while_it_stays() {
    for gone_early in [false, true] {
        let mut s = cohort(&["All-Fates Stalker", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        let stalker = enter_until_target(&mut s, "All-Fates Stalker");
        assert!(s.choose_target(Target::Permanent(ogre)));
        if gone_early {
            move_card(&mut s, stalker, ZoneType::Graveyard);
        }
        settle(&mut s);
        if gone_early {
            assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
            continue;
        }
        assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 0);
        move_and_settle(&mut s, stalker, ZoneType::Graveyard);
        assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
    }
}

/// Warp {X}{G} announces X; the warp exile passes every counter on.
#[test]
fn warp_broodguard_elite_passes_its_counters_on() {
    let mut s = cohort(&["Broodguard Elite", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    let card = force_new_card_in_hand(&mut s, 0, "Broodguard Elite");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(&mut s, |a| {
        matches!(a, Action::CastSpell {
            object, route: Some(managym::flow::cast_permission::PlayRoute::SelfCard(_)), ..
        } if *object == card)
    });
    choose_mode(&mut s, 3);
    crate::support::play::pay_rest(&mut s);
    let entered = resolve_cast(&mut s);
    let elite = s.game().state.permanent_of(entered).unwrap();
    assert_eq!(counters_of(&s, elite, CounterKind::PlusOnePlusOne), 3);
    set_counters(&mut s, elite, CounterKind::Stun, 1);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 3);
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
}

#[test]
fn warp_codecracker_hound_keeps_one_of_two() {
    let mut s = cohort(&["Codecracker Hound", "Gray Ogre", "Hill Giant"]);
    let top = pin_top(&mut s, &["Gray Ogre", "Hill Giant"]);
    enter_until_decision(&mut s, "Codecracker Hound");
    select_card(&mut s, top[1]);
    settle(&mut s);
    let after = |s: &Scenario, card| zone_of(s, s.game().state.zones.successor(card).unwrap());
    assert_eq!(after(&s, top[1]), Some(ZoneType::Hand));
    assert_eq!(after(&s, top[0]), Some(ZoneType::Graveyard));
}

#[test]
fn warp_memorial_team_leader_pumps_others_on_its_controllers_turn() {
    let mut s = cohort(&["Memorial Team Leader", "Gray Ogre"]);
    let leader = on_board(&mut s, "Memorial Team Leader");
    let ogre = on_board(&mut s, "Gray Ogre");
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert_eq!(s.game().characteristics(leader).power, 4);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ogre).power, 2);
}

/// Simultaneous deaths trigger once each, the source included, from last
/// known information.
#[test]
fn warp_rayblade_trooper_and_susurian_voidborn_see_simultaneous_deaths() {
    for name in ["Rayblade Trooper", "Susurian Voidborn"] {
        let mut s = cohort(&[name, "Gray Ogre", "Day of Judgment"]);
        let source = on_board(&mut s, name);
        let ogre = on_board(&mut s, "Gray Ogre");
        for id in [source, ogre] {
            set_counters(&mut s, id, CounterKind::PlusOnePlusOne, 1);
        }
        let wrath = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
        cast_card(&mut s, wrath);
        // Resolving it and then both triggers, ordering them as offered.
        for _ in 0..4 {
            settle(&mut s);
        }
        if name == "Rayblade Trooper" {
            assert_eq!(
                s.battlefield_permanents_named(0, "Human Soldier Token")
                    .len(),
                2
            );
        } else {
            s.assert_life(0, 22);
            s.assert_life(1, 18);
        }
    }
}

#[test]
fn warp_starfield_shepherd_finds_a_plains_or_a_one_drop() {
    let mut s = cohort(&[
        "Starfield Shepherd",
        "Plains",
        "Forest",
        "Llanowar Elves",
        "Gray Ogre",
    ]);
    enter_until_decision(&mut s, "Starfield Shepherd");
    let mut names: Vec<_> = offered_cards(&s)
        .into_iter()
        .map(|card| {
            crate::support::inspect::current_object(&s, card)
                .name
                .clone()
        })
        .collect();
    names.sort();
    names.dedup();
    assert_eq!(names, ["Llanowar Elves", "Plains"]);
}

/// Full Bore's rider reads the creature's own cast: not a printed ability,
/// and not a later normal cast of the same card.
#[test]
fn keyword_full_bore_rewards_only_a_warped_creature() {
    for warped in [true, false] {
        let mut s = cohort(&["Full Bore", "Weftstalker Ardent"]);
        let card = force_new_card_in_hand(&mut s, 0, "Weftstalker Ardent");
        if warped {
            cast_printed_warp(&mut s, card);
        } else {
            cast_card(&mut s, card);
        }
        let entered = resolve_cast(&mut s);
        let creature = s.game().state.permanent_of(entered).unwrap();
        s.set_player_mana_pool(0, "R");
        let bore = force_new_card_in_hand(&mut s, 0, "Full Bore");
        cast_card(&mut s, bore);
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(&mut s);
        assert_eq!(s.game().characteristics(creature).power, 5);
        assert_eq!(keywords(&s, creature).has(Keyword::Trample), warped);
        assert_eq!(keywords(&s, creature).has(Keyword::Haste), warped);
    }
}

/// Blade of the Swarm reaches any face-up warp card in exile, whoever owns it
/// and however it got there.
#[test]
fn keyword_blade_of_the_swarm_bottoms_an_exiled_warp_card() {
    let mut s = cohort(&[
        "Blade of the Swarm",
        "Bygone Colossus",
        "Gray Ogre",
        "Gandalf, Goblins' Bane",
    ]);
    // Flameshape exiles two face down: hidden, so Blade cannot find them.
    let hidden = pin_top(&mut s, &["Bygone Colossus"])[0];
    let gandalf = force_new_card_in_hand(&mut s, 0, "Gandalf, Goblins' Bane");
    crate::support::play::cast_profile(
        &mut s,
        gandalf,
        managym::state::card::SpellProfile::Adventure,
    );
    settle(&mut s);
    let hidden = s.game().state.zones.successor(hidden).unwrap();
    assert_eq!(zone_of(&s, hidden), Some(ZoneType::Exile));
    let mine = force_new_card_in_hand(&mut s, 0, "Bygone Colossus");
    let mine = move_card(&mut s, mine, ZoneType::Exile);
    let theirs = force_new_card_in_hand(&mut s, 1, "Bygone Colossus");
    let theirs = move_card(&mut s, theirs, ZoneType::Exile);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    move_card(&mut s, ogre, ZoneType::Exile);
    let card = crate::support::inspect::library_card(&s, 0, "Blade of the Swarm");
    move_card(&mut s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    choose_mode(&mut s, 1);
    let mut offered = offered_targets(&s);
    offered.sort_by_key(|target| format!("{target:?}"));
    let mut expected = vec![Target::ExiledCard(mine), Target::ExiledCard(theirs)];
    expected.sort_by_key(|target| format!("{target:?}"));
    assert_eq!(offered, expected);
    assert!(s.choose_target(Target::ExiledCard(theirs)));
    settle(&mut s);
    let bottomed = s.game().state.zones.successor(theirs).unwrap();
    assert_eq!(zone_of(&s, bottomed), Some(ZoneType::Library));
    assert_eq!(crate::support::inspect::library(&s, 1)[0], bottomed);
}

/// A copy of a warped creature was never cast.
#[test]
fn keyword_full_bore_ignores_a_copy_of_a_warped_creature() {
    let mut s = cohort(&["Full Bore", "Weftstalker Ardent", "Clone"]);
    let card = force_new_card_in_hand(&mut s, 0, "Weftstalker Ardent");
    cast_printed_warp(&mut s, card);
    let entered = resolve_cast(&mut s);
    let warped = s.game().state.permanent_of(entered).unwrap();
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    let clone = force_new_card_in_hand(&mut s, 0, "Clone");
    cast_card(&mut s, clone);
    let spell = top_spell(&s).object;
    s.pass_priority();
    s.pass_priority();
    assert!(s.choose_target(Target::Permanent(warped)));
    settle(&mut s);
    let copy = s.game().state.zones.successor(spell).unwrap();
    let copy = s.game().state.permanent_of(copy).unwrap();
    let bore = force_new_card_in_hand(&mut s, 0, "Full Bore");
    cast_card(&mut s, bore);
    assert!(s.choose_target(Target::Permanent(copy)));
    settle(&mut s);
    assert!(!keywords(&s, copy).has(Keyword::Trample));
}

/// "One or more tokens enter" is one trigger, repeated once for the batch.
#[test]
fn warp_starfield_vocalist_repeats_a_batched_token_trigger_once() {
    let mut s = cohort(&[
        "Starfield Vocalist",
        "Exalted Sunborn",
        "Pinnacle Emissary",
        "All-Fates Scroll",
        "Mister Fantastic, Reed Richards",
    ]);
    for name in [
        "Starfield Vocalist",
        "Exalted Sunborn",
        "Pinnacle Emissary",
        "Mister Fantastic, Reed Richards",
    ] {
        on_board(&mut s, name);
    }
    let before = hand(&s, 0).len();
    let scroll = force_new_card_in_hand(&mut s, 0, "All-Fates Scroll");
    cast_card(&mut s, scroll);
    for _ in 0..8 {
        settle(&mut s);
    }
    assert_eq!(s.battlefield_permanents_named(0, "Drone Token").len(), 2);
    assert_eq!(hand(&s, 0).len(), before + 2);
}

#[test]
fn warp_codecracker_hound_takes_the_only_card() {
    let mut s = cohort(&["Codecracker Hound", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    let library = crate::support::inspect::library(&s, 0);
    let hound = crate::support::inspect::library_card(&s, 0, "Codecracker Hound");
    for card in library
        .into_iter()
        .filter(|card| *card != top && *card != hound)
    {
        move_card(&mut s, card, ZoneType::Exile);
    }
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    enter_and_settle(&mut s, "Codecracker Hound");
    let card = s.game().state.zones.successor(top).unwrap();
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

use crate::support::inspect::observed;
use crate::support::{
    game::clear_summoning_sickness,
    play::{attack_with, attack_with_group, offers_ability, pass_until},
};
use managym::state::mana::Color;
use managym::{agent::action::ActionSpaceKind, state::game_object::PermanentId};

/// CR 702.184: below its number a Spacecraft is a noncreature artifact; at it,
/// an artifact creature with the printed size and keywords.
#[test]
fn station_second_cohort_spacecraft_wake_at_their_printed_number() {
    use Keyword::{Deathtouch, Flying, Lifelink, Trample, Vigilance};
    for (name, charge, size, printed) in [
        ("Dawnsire, Sunstar Dreadnought", 20, (20, 20), &[Flying][..]),
        ("Entropic Battlecruiser", 8, (3, 10), &[Flying, Deathtouch]),
        ("Extinguisher Battleship", 5, (10, 10), &[Flying, Trample]),
        ("Fell Gravship", 8, (3, 2), &[Flying, Lifelink]),
        ("Infinite Guideline Station", 12, (7, 15), &[Flying]),
        ("Larval Scoutlander", 7, (3, 3), &[Flying]),
        ("Rescue Skiff", 10, (5, 6), &[Flying]),
        ("Sledge-Class Seedship", 7, (4, 5), &[Flying]),
        ("Specimen Freighter", 9, (4, 7), &[Flying]),
        ("Susurian Dirgecraft", 7, (4, 3), &[Flying]),
        ("Synthesizer Labship", 9, (4, 4), &[Flying, Vigilance]),
        ("The Seriema", 7, (5, 5), &[Flying]),
        ("Wurmwall Sweeper", 4, (2, 2), &[Flying]),
    ] {
        let mut s = cohort(&[name]);
        let ship = on_board(&mut s, name);
        for (counters, awake) in [(charge - 1, false), (charge, true)] {
            set_counters(&mut s, ship, CounterKind::Charge, counters);
            let view = s.game().characteristics(ship);
            assert_eq!(view.is_creature(), awake, "{name} at {counters}");
            for &keyword in printed {
                assert_eq!(view.keywords.has(keyword), awake, "{name} {keyword:?}");
            }
            if awake {
                assert_eq!((view.power, view.toughness), size, "{name}");
            }
        }
    }
}

fn charged(s: &mut Scenario, name: &str, charge: i32) -> PermanentId {
    let permanent = on_board(s, name);
    set_counters(s, permanent, CounterKind::Charge, charge);
    permanent
}

fn named(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

fn attack(s: &mut Scenario, attacker: PermanentId) {
    clear_summoning_sickness(s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(s, attacker);
}

#[test]
fn station_planets_grant_their_ability_at_twelve() {
    for name in [
        "Adagia, Windswept Bastion",
        "Evendo, Waking Haven",
        "Kavaron, Memorial World",
        "Susur Secundi, Void Altar",
    ] {
        let mut s = cohort(&[name, "Gray Ogre", "Sol Ring"]);
        s.allow_priority_floats();
        let planet = charged(&mut s, name, 11);
        on_board(&mut s, "Gray Ogre");
        on_board(&mut s, "Sol Ring");
        assert!(!offers_ability(&mut s, planet, 2), "{name}");
        set_counters(&mut s, planet, CounterKind::Charge, 12);
        assert!(offers_ability(&mut s, planet, 2), "{name}");
    }
}

#[test]
fn station_adagia_copies_become_legendary_and_both_stay() {
    let mut s = cohort(&["Adagia, Windswept Bastion", "Sol Ring"]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    let ring = on_board(&mut s, "Sol Ring");
    activate(&mut s, adagia, 2);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ring)));
    }
    settle(&mut s);
    let rings = s.battlefield_permanents_named(0, "Sol Ring");
    assert_eq!(rings.len(), 2);
    let legendary = rings
        .iter()
        .filter(|&&id| observed(&s, id).characteristics.is_legendary)
        .count();
    assert_eq!(legendary, 1);
}

/// A copied Aura enters without targeting: its controller chooses a host.
#[test]
fn station_adagia_copies_an_aura_onto_a_new_host() {
    let mut s = cohort(&["Adagia, Windswept Bastion", "Pacifism", "Gray Ogre"]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let aura = force_new_card_in_hand(&mut s, 0, "Pacifism");
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let aura = s.battlefield_permanents_named(0, "Pacifism")[0];
    activate(&mut s, adagia, 2);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(aura)));
    }
    settle(&mut s);
    assert_eq!(named(&s, 0, "Pacifism"), 2);
}

#[test]
fn station_dawnsire_strikes_once_per_attack_before_it_is_a_creature() {
    let mut s = cohort(&["Dawnsire, Sunstar Dreadnought", "Gray Ogre", "Hill Giant"]);
    let dawnsire = charged(&mut s, "Dawnsire, Sunstar Dreadnought", 10);
    let attackers = [
        on_board(&mut s, "Gray Ogre"),
        on_board(&mut s, "Hill Giant"),
    ];
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    for id in attackers {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &attackers);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert!(!s.game().characteristics(dawnsire).is_creature());
    assert_eq!(named(&s, 1, "Hill Giant"), 0);
    assert!(s.game().state.stack_objects.is_empty());
}

/// XMage regression 14046: the 1+ discard trigger works while the Battlecruiser
/// is not yet a creature, once per card.
#[test]
fn station_entropic_battlecruiser_punishes_each_discarded_card() {
    let mut s = cohort(&["Entropic Battlecruiser", "Ozai's Cruelty", "Gray Ogre"]);
    charged(&mut s, "Entropic Battlecruiser", 1);
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Ozai's Cruelty");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    for _ in 0..4 {
        settle(&mut s);
    }
    // Two damage from the spell, then three for each card.
    s.assert_life(1, 12);
}

#[test]
fn station_entropic_battlecruiser_attack_takes_a_card_or_three_life() {
    for held in [0, 1] {
        let mut s = cohort(&["Entropic Battlecruiser", "Gray Ogre"]);
        let ship = charged(&mut s, "Entropic Battlecruiser", 8);
        if held == 1 {
            force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        }
        attack(&mut s, ship);
        settle(&mut s);
        assert!(hand(&s, 1).is_empty());
        // Before combat damage: three for the card, or for failing to discard.
        s.assert_life(1, 17);
    }
}

#[test]
fn station_evendo_taps_for_green_per_creature_and_cannot_fund_itself() {
    let mut s = five_color_unfunded_setup(&["Evendo, Waking Haven", "Gray Ogre"]);
    s.allow_priority_floats();
    let evendo = charged(&mut s, "Evendo, Waking Haven", 12);
    on_board(&mut s, "Gray Ogre");
    on_board(&mut s, "Gray Ogre");
    assert!(!offers_ability(&mut s, evendo, 2));
    s.set_player_mana_pool(0, "G");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, evendo, 2);
    crate::support::play::pay_rest(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &managym::state::mana::Mana::parse("GG")
    );
}

#[test]
fn station_kavaron_makes_a_robot_and_rallies() {
    let mut s = cohort(&["Kavaron, Memorial World", "Gray Ogre"]);
    let kavaron = charged(&mut s, "Kavaron, Memorial World", 12);
    let ogre = on_board(&mut s, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    activate(&mut s, kavaron, 2);
    if !offered_cards(&s).is_empty() {
        let land = card_of(&s, land);
        select_card(&mut s, land);
    }
    settle(&mut s);
    assert_eq!(named(&s, 0, "Forest"), 0);
    assert_eq!(named(&s, 0, "Robot Token"), 1);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
}

#[test]
fn station_susur_secundi_draws_the_sacrificed_power() {
    let mut s = cohort(&["Susur Secundi, Void Altar", "Hill Giant"]);
    let susur = charged(&mut s, "Susur Secundi, Void Altar", 12);
    let giant = on_board(&mut s, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    activate(&mut s, susur, 2);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hill Giant"), 0);
    assert_eq!(hand(&s, 0).len(), 4);
    s.assert_life(0, 18);
}

/// The damage is part of the targeted ability: without its target, none of it
/// happens.
#[test]
fn station_extinguisher_battleship_sweeps_only_with_a_legal_target() {
    for gone in [false, true] {
        let mut s = cohort(&["Extinguisher Battleship", "Sol Ring", "Hill Giant"]);
        let ring = on_board(&mut s, "Sol Ring");
        let ring_card = card_of(&s, ring);
        on_board(&mut s, "Hill Giant");
        let ship = crate::support::inspect::library_card(&s, 0, "Extinguisher Battleship");
        move_card(&mut s, ship, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ring)));
        if gone {
            move_card(&mut s, ring_card, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(named(&s, 0, "Sol Ring"), 0);
        assert_eq!(named(&s, 0, "Hill Giant"), usize::from(gone));
    }
}

/// The return is mandatory and untargeted, so it can take a card just milled.
#[test]
fn station_fell_gravship_mills_then_returns_a_creature() {
    let mut s = cohort(&["Fell Gravship", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    enter_until_decision(&mut s, "Fell Gravship");
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

/// The Station is multicolored and counts itself; colour is read after layer 5.
#[test]
fn station_infinite_guideline_counts_multicolored_permanents() {
    let mut s = cohort(&[
        "Infinite Guideline Station",
        "Pinnacle Emissary",
        "Gray Ogre",
    ]);
    on_board(&mut s, "Pinnacle Emissary");
    on_board(&mut s, "Gray Ogre");
    let painted = on_board(&mut s, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        painted,
        Modification::AddColors([Color::Blue].into_iter().collect()),
    );
    enter_and_settle(&mut s, "Infinite Guideline Station");
    let robots = s.battlefield_permanents_named(0, "Robot Token");
    // Emissary, the painted Ogre and the Station; not the plain Ogre.
    assert_eq!(robots.len(), 3);
    assert!(robots.iter().all(|&robot| tapped(&s, robot)));
    let station = s.battlefield_permanents_named(0, "Infinite Guideline Station")[0];
    set_counters(&mut s, station, CounterKind::Charge, 12);
    let before = hand(&s, 0).len();
    attack(&mut s, station);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 3);
}

#[test]
fn station_larval_scoutlander_trades_a_land_for_two_basics() {
    for accept in [false, true] {
        let mut s = cohort(&["Larval Scoutlander"]);
        let land = s.force_permanent_on_battlefield(0, "Forest");
        let land_card = card_of(&s, land);
        enter_until_decision(&mut s, "Larval Scoutlander");
        if accept {
            select_card(&mut s, land_card);
            for name in ["Island", "Swamp"] {
                let card = crate::support::inspect::library_card(&s, 0, name);
                select_card(&mut s, card);
            }
        }
        settle(&mut s);
        assert_eq!(named(&s, 0, "Forest"), usize::from(!accept));
        assert_eq!(named(&s, 0, "Island"), usize::from(accept));
        assert_eq!(named(&s, 0, "Swamp"), usize::from(accept));
    }
}

#[test]
fn station_rescue_skiff_returns_a_creature_or_enchantment() {
    let mut s = cohort(&["Rescue Skiff", "Gray Ogre"]);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    move_card(&mut s, ogre, ZoneType::Graveyard);
    enter_and_settle(&mut s, "Rescue Skiff");
    assert_eq!(named(&s, 0, "Gray Ogre"), 1);
}

#[test]
fn station_rescue_skiff_returns_an_aura_to_a_chosen_host() {
    let mut s = cohort(&["Rescue Skiff", "Pacifism", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let aura = force_new_card_in_hand(&mut s, 0, "Pacifism");
    move_card(&mut s, aura, ZoneType::Graveyard);
    let skiff = crate::support::inspect::library_card(&s, 0, "Rescue Skiff");
    move_card(&mut s, skiff, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    // The trigger targets the card; the host is chosen as it enters.
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let card = s.game().state.zones.successor(aura).unwrap();
    assert!(s.choose_target(Target::GraveyardCard(card)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(named(&s, 0, "Pacifism"), 1);
}

#[test]
fn station_sledge_class_seedship_drops_a_creature_when_it_attacks() {
    let mut s = cohort(&["Sledge-Class Seedship", "Hill Giant"]);
    let ship = charged(&mut s, "Sledge-Class Seedship", 7);
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    attack(&mut s, ship);
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    select_card(&mut s, giant);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hill Giant"), 1);
}

#[test]
fn station_specimen_freighter_bounces_two_and_mills_the_defender() {
    let mut s = cohort(&["Specimen Freighter", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = crate::support::inspect::library_card(&s, 0, "Specimen Freighter");
    move_card(&mut s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), 2);
    let ship = on_board(&mut s, "Specimen Freighter");
    set_counters(&mut s, ship, CounterKind::Charge, 9);
    let before = crate::support::inspect::library(&s, 1).len();
    attack(&mut s, ship);
    settle(&mut s);
    assert_eq!(crate::support::inspect::library(&s, 1).len(), before - 4);
}

#[test]
fn station_susurian_dirgecraft_takes_a_nontoken_creature() {
    let mut s = cohort(&["Susurian Dirgecraft", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_and_settle(&mut s, "Susurian Dirgecraft");
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
}

#[test]
fn station_synthesizer_labship_animates_another_artifact() {
    let mut s = cohort(&["Synthesizer Labship", "Sol Ring"]);
    charged(&mut s, "Synthesizer Labship", 2);
    let ring = on_board(&mut s, "Sol Ring");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    let view = s.game().characteristics(ring);
    assert!(view.is_creature() && view.keywords.has(Keyword::Flying));
    assert_eq!((view.power, view.toughness), (2, 2));
}

#[test]
fn station_synthesizer_labship_base_size_replaces_a_stationed_one() {
    let mut s = cohort(&["Synthesizer Labship", "Wurmwall Sweeper", "Rescue Skiff"]);
    charged(&mut s, "Synthesizer Labship", 2);
    let skiff = charged(&mut s, "Rescue Skiff", 10);
    set_counters(&mut s, skiff, CounterKind::PlusOnePlusOne, 1);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(skiff)));
    settle(&mut s);
    let view = s.game().characteristics(skiff);
    assert_eq!((view.power, view.toughness), (3, 3));
}

/// Indestructible follows other legendary creatures as they tap and untap.
#[test]
fn station_the_seriema_protects_only_tapped_legends() {
    let mut s = cohort(&["The Seriema", "Tannuk, Steadfast Second"]);
    charged(&mut s, "The Seriema", 7);
    let legend = on_board(&mut s, "Tannuk, Steadfast Second");
    assert!(!keywords(&s, legend).has(Keyword::Indestructible));
    attack(&mut s, legend);
    assert!(keywords(&s, legend).has(Keyword::Indestructible));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!tapped(&s, legend));
    assert!(!keywords(&s, legend).has(Keyword::Indestructible));
}

#[test]
fn station_the_seriema_searches_for_a_legend() {
    let mut s = cohort(&["The Seriema", "Tannuk, Steadfast Second"]);
    enter_until_decision(&mut s, "The Seriema");
    let legend = crate::support::inspect::library_card(&s, 0, "Tannuk, Steadfast Second");
    select_card(&mut s, legend);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn station_wurmwall_sweeper_surveils_two() {
    let mut s = cohort(&["Wurmwall Sweeper", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Gray Ogre", "Gray Ogre"]);
    enter_until_decision(&mut s, "Wurmwall Sweeper");
    select_card(&mut s, top[0]);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        settle(&mut s);
    }
    assert_eq!(
        zone_of(&s, s.game().state.zones.successor(top[0]).unwrap()),
        Some(ZoneType::Graveyard)
    );
}

/// A board with nothing but what the test puts there, paid automatically.
fn cost_board(names: &[&str]) -> Scenario {
    let mut s = five_color_unfunded_setup(names);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s
}

/// The X values offered after activating ability `index`.
fn cost_offered_x(s: &mut Scenario, source: PermanentId, index: usize) -> Vec<usize> {
    activate(s, source, index);
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect()
}

/// CR 702.51a: a multicolored creature pays one mana of either of its colors.
#[test]
fn cost_vote_out_convokes_with_a_multicolored_creature() {
    let mut s = cost_board(&[
        "Vote Out",
        "Morcant's Loyalist",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    on_board(&mut s, "Morcant's Loyalist");
    on_board(&mut s, "Gray Ogre");
    on_board(&mut s, "Hill Giant");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Vote Out");
    assert!(!castable(&mut s, spell), "three creatures cannot pay four");
    on_board(&mut s, "Llanowar Elves");
    assert!(castable(&mut s, spell), "the Loyalist pays {{B}}");
    s.game_mut().mana_payment = [ManaPayment::Manual; 2];
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(victim)));
    for _ in 0..8 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
}

/// The helper is any untapped permanent, even a summoning-sick creature; the
/// Pollinator itself must not be sick and cannot be its own helper.
#[test]
fn cost_gene_pollinator_taps_another_permanent_for_mana() {
    let mut s = cost_board(&["Gene Pollinator", "Gray Ogre"]);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    let pollinator = on_board(&mut s, "Gene Pollinator");
    clear_summoning_sickness(&mut s, pollinator);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!offers_ability(&mut s, pollinator, 0), "no helper");
    let ogre = on_board(&mut s, "Gray Ogre");
    // The lone helper is no choice; only the color is.
    activate(&mut s, pollinator, 0);
    choose_mode(&mut s, 0);
    assert!(tapped(&s, ogre) && tapped(&s, pollinator));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);

    let mut s = cost_board(&["Gene Pollinator", "Gray Ogre"]);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    let pollinator = on_board(&mut s, "Gene Pollinator");
    on_board(&mut s, "Gray Ogre");
    assert!(!offers_ability(&mut s, pollinator, 0), "summoning sick");
}

/// {U} is for artifact spells; {U}{U} only for abilities of artifact sources,
/// from any zone.
#[test]
fn cost_steelswarm_operator_restricts_each_ability() {
    let mut s = cost_board(&[
        "Steelswarm Operator",
        "Sol Ring",
        "Llanowar Elves",
        "Shivan Dragon",
        "Spider-Slayer, Hatred Honed",
        "Quantum Riddler",
    ]);
    let operator = on_board(&mut s, "Steelswarm Operator");
    clear_summoning_sickness(&mut s, operator);
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    assert!(castable(&mut s, ring));
    assert!(!castable(&mut s, elves));
    // With an Island, {1}{U} is two blue short of a second source.
    let riddler = force_new_card_in_hand(&mut s, 0, "Quantum Riddler");
    let island = s.force_permanent_on_battlefield(0, "Island");
    assert!(!castable(&mut s, riddler), "not an artifact spell");
    assert!(!tapped(&s, island));
    let dragon = on_board(&mut s, "Shivan Dragon");
    assert!(!offers_ability(&mut s, dragon, 0));
    // Spider-Slayer's {6} exile ability: two from the Operator and four more.
    let slayer = crate::support::inspect::library_card(&s, 0, "Spider-Slayer, Hatred Honed");
    move_card(&mut s, slayer, ZoneType::Graveyard);
    for _ in 0..4 {
        let land = s.force_permanent_on_battlefield(0, "Island");
        assert!(!tapped(&s, land));
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    let slayer = crate::support::inspect::now(&s, slayer);
    assert!(crate::support::inspect::can_activate_card(&s, slayer));
}

/// The price counts differently named lands once each.
#[test]
fn cost_survey_mechan_costs_less_for_each_land_name() {
    let mut s = cost_board(&["Survey Mechan"]);
    let mechan = on_board(&mut s, "Survey Mechan");
    for name in ["Island", "Island", "Swamp", "Forest", "Mountain", "Plains"] {
        s.force_permanent_on_battlefield(0, name);
    }
    // Five names: {5}, with six lands.
    assert!(offers_ability(&mut s, mechan, 0));
    activate(&mut s, mechan, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    let before = hand(&s, 0).len();
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (23, 17));
    assert_eq!(hand(&s, 0).len(), before + 3);
    assert_eq!(named(&s, 0, "Survey Mechan"), 0);

    let mut s = cost_board(&["Survey Mechan"]);
    let mechan = on_board(&mut s, "Survey Mechan");
    for _ in 0..8 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    assert!(!offers_ability(&mut s, mechan, 0), "one name leaves {{9}}");
}

/// Dyadrine counts mana spent, so putting it onto the battlefield gives none.
#[test]
fn cost_dyadrine_counts_the_mana_spent() {
    let mut s = cohort(&["Dyadrine, Synthesis Amalgam"]);
    let card = force_new_card_in_hand(&mut s, 0, "Dyadrine, Synthesis Amalgam");
    cast_card(&mut s, card);
    choose_mode(&mut s, 3);
    settle(&mut s);
    let dyadrine = s.battlefield_permanents_named(0, "Dyadrine, Synthesis Amalgam")[0];
    assert_eq!(counters_of(&s, dyadrine, CounterKind::PlusOnePlusOne), 5);

    let mut s = cohort(&["Dyadrine, Synthesis Amalgam"]);
    enter_and_settle(&mut s, "Dyadrine, Synthesis Amalgam");
    let dyadrine = s.battlefield_permanents_named(0, "Dyadrine, Synthesis Amalgam")[0];
    assert_eq!(counters_of(&s, dyadrine, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn cost_dyadrine_removes_a_counter_from_exactly_two_creatures() {
    for creatures in [1, 3] {
        let mut s = cohort(&["Dyadrine, Synthesis Amalgam", "Gray Ogre"]);
        on_board(&mut s, "Dyadrine, Synthesis Amalgam");
        let ogres: Vec<_> = (0..creatures)
            .map(|_| {
                let ogre = on_board(&mut s, "Gray Ogre");
                set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
                ogre
            })
            .collect();
        let hand_before = hand(&s, 0).len();
        attack(&mut s, ogres[0]);
        if creatures == 1 {
            settle(&mut s);
            assert_eq!(named(&s, 0, "Robot Token"), 0);
            continue;
        }
        for _ in 0..4 {
            if s.action_space().kind == ActionSpaceKind::Modal {
                break;
            }
            s.pass_priority();
        }
        choose_mode(&mut s, 0);
        for &ogre in &ogres[..2] {
            let card = card_of(&s, ogre);
            select_card(&mut s, card);
        }
        settle(&mut s);
        assert_eq!(named(&s, 0, "Robot Token"), 1);
        assert_eq!(hand(&s, 0).len(), hand_before + 1);
        let left: Vec<_> = ogres
            .iter()
            .map(|&ogre| counters_of(&s, ogre, CounterKind::PlusOnePlusOne))
            .collect();
        assert_eq!(left, [0, 0, 1]);
    }
}

/// With nothing else to tap, or on declining, the Bridge is sacrificed.
#[test]
fn cost_command_bridge_taps_a_permanent_or_is_sacrificed() {
    let mut s = cost_board(&["Command Bridge"]);
    enter_and_settle(&mut s, "Command Bridge");
    assert_eq!(named(&s, 0, "Command Bridge"), 0);

    let mut s = cost_board(&["Command Bridge", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    let card = crate::support::inspect::library_card(&s, 0, "Command Bridge");
    move_card(&mut s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..6 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    for _ in 0..4 {
        if tapped(&s, ogre) {
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(named(&s, 0, "Command Bridge"), 1);
}

#[test]
fn cost_scrounge_for_eternity_returns_a_card_and_makes_a_lander() {
    let mut s = cohort(&["Scrounge for Eternity", "Gray Ogre", "Wurmwall Sweeper"]);
    let sweeper = crate::support::inspect::library_card(&s, 0, "Wurmwall Sweeper");
    move_card(&mut s, sweeper, ZoneType::Graveyard);
    let sweeper = crate::support::inspect::now(&s, sweeper);
    on_board(&mut s, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Scrounge for Eternity");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::GraveyardCard(sweeper)));
    // The sacrifice is chosen after the target.
    for _ in 0..3 {
        if named(&s, 0, "Gray Ogre") == 0 {
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
    assert_eq!(named(&s, 0, "Wurmwall Sweeper"), 1);
    assert_eq!(named(&s, 0, "Lander Token"), 1);
}

#[test]
fn cost_lander_token_finds_declines_or_finds_nothing() {
    for (lands, take) in [(16, true), (16, false), (0, false)] {
        let deck: std::collections::BTreeMap<String, usize> = [
            ("Scrounge for Eternity", 4),
            ("Gray Ogre", 30),
            ("Forest", lands),
        ]
        .into_iter()
        .filter(|&(_, count)| count > 0)
        .map(|(name, count)| (name.to_string(), count))
        .collect();
        let mut s = Scenario::new(deck.clone(), deck, 161);
        s.advance_to_active_step(0, StepKind::Main);
        s.game_mut().scenario_clear_hand(PlayerId(0));
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.set_player_mana_pool(0, "BBBBBBBB");
        on_board(&mut s, "Gray Ogre");
        let ogre = crate::support::inspect::library_card(&s, 0, "Gray Ogre");
        move_card(&mut s, ogre, ZoneType::Graveyard);
        let ogre = crate::support::inspect::now(&s, ogre);
        let spell = force_new_card_in_hand(&mut s, 0, "Scrounge for Eternity");
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
        for _ in 0..3 {
            if named(&s, 0, "Gray Ogre") == 0 {
                break;
            }
            s.step_action(0);
        }
        settle(&mut s);
        let lander = s.battlefield_permanents_named(0, "Lander Token")[0];
        activate(&mut s, lander, 0);
        for _ in 0..6 {
            if s.action_space().kind != ActionSpaceKind::Priority || !offered_cards(&s).is_empty() {
                break;
            }
            s.pass_priority();
        }
        let found = offered_cards(&s).first().copied();
        assert_eq!(found.is_some(), lands > 0);
        if take {
            select_card(&mut s, found.unwrap());
        }
        settle(&mut s);
        assert_eq!(named(&s, 0, "Lander Token"), 0);
        assert_eq!(named(&s, 0, "Forest"), usize::from(take));
        if take {
            let forest = s.battlefield_permanents_named(0, "Forest")[0];
            assert!(tapped(&s, forest));
        }
    }
}

/// X counts untapped artifacts, may be zero, and drops when an artifact is
/// needed to pay the {2}.
#[test]
fn cost_secluded_starforge_taps_x_artifacts() {
    let mut s = cost_board(&["Secluded Starforge", "Hullcarver", "Sol Ring", "Gray Ogre"]);
    let forge = on_board(&mut s, "Secluded Starforge");
    let ogre = on_board(&mut s, "Gray Ogre");
    for _ in 0..3 {
        on_board(&mut s, "Hullcarver");
    }
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    assert_eq!(cost_offered_x(&mut s, forge, 1), [0, 1, 2, 3]);
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 4);
    let untapped = s
        .battlefield_permanents_named(0, "Hullcarver")
        .into_iter()
        .filter(|&id| !tapped(&s, id))
        .count();
    assert_eq!(untapped, 1);

    // Sol Ring is the only source of {2}, so it cannot also be tapped for X.
    let mut s = cost_board(&["Secluded Starforge", "Hullcarver", "Sol Ring", "Gray Ogre"]);
    let forge = on_board(&mut s, "Secluded Starforge");
    on_board(&mut s, "Gray Ogre");
    on_board(&mut s, "Hullcarver");
    on_board(&mut s, "Sol Ring");
    assert_eq!(cost_offered_x(&mut s, forge, 1), [0, 1]);

    let mut s = cost_board(&["Secluded Starforge", "Gray Ogre"]);
    let forge = on_board(&mut s, "Secluded Starforge");
    on_board(&mut s, "Gray Ogre");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    assert!(offers_ability(&mut s, forge, 1), "X = 0");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!offers_ability(&mut s, forge, 1), "sorcery timing");
}

#[test]
fn cost_secluded_starforge_offers_every_x_on_a_wide_board() {
    let deck: std::collections::BTreeMap<String, usize> = [
        ("Secluded Starforge", 4),
        ("Hullcarver", 40),
        ("Gray Ogre", 4),
        ("Island", 16),
    ]
    .into_iter()
    .map(|(name, count)| (name.to_string(), count))
    .collect();
    let mut s = Scenario::new(deck.clone(), deck, 161);
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let forge = on_board(&mut s, "Secluded Starforge");
    on_board(&mut s, "Gray Ogre");
    for _ in 0..40 {
        on_board(&mut s, "Hullcarver");
    }
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    assert_eq!(cost_offered_x(&mut s, forge, 1).len(), 41);
}

/// Mm'menon's mana casts the artifact on top of the library and nothing from
/// hand; floating mana keeps the restriction.
#[test]
fn cost_mmmenon_mana_is_for_spells_outside_the_hand() {
    let mut s = cost_board(&[
        "Mm'menon, the Right Hand",
        "Sol Ring",
        "Hullcarver",
        "Secluded Starforge",
        "My Precious",
    ]);
    on_board(&mut s, "Mm'menon, the Right Hand");
    let carver = on_board(&mut s, "Hullcarver");
    clear_summoning_sickness(&mut s, carver);
    let in_hand = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    assert!(!castable(&mut s, in_hand), "no mana from hand");
    let top = pin_top(&mut s, &["Sol Ring"]);
    assert!(castable(&mut s, top[0]));
    cast_card(&mut s, top[0]);
    settle(&mut s);
    assert!(tapped(&s, carver));
    assert_eq!(named(&s, 0, "Sol Ring"), 1);

    // Four granted {U} and one Island cannot pay an ability's {5}.
    let forge = on_board(&mut s, "Secluded Starforge");
    for _ in 0..3 {
        let carver = on_board(&mut s, "Hullcarver");
        clear_summoning_sickness(&mut s, carver);
    }
    on_board(&mut s, "My Precious");
    s.force_permanent_on_battlefield(0, "Island");
    assert!(!offers_ability(&mut s, forge, 2));
}

/// Cast a fresh card from hand and stop at its first target choice or settle.
fn exact_cast(s: &mut Scenario, name: &str, targets: &[PermanentId]) {
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    for &target in targets {
        assert!(s.choose_target(Target::Permanent(target)), "{name}");
    }
}

#[test]
fn exact_xu_ifit_returns_a_bare_skeleton() {
    for name in ["Dockworker Drone", "Mouth of the Storm"] {
        let mut s = cohort(&[
            "Xu-Ifit, Osteoharmonist",
            name,
            "Gray Ogre",
            "Systems Override",
        ]);
        let xu = on_board(&mut s, "Xu-Ifit, Osteoharmonist");
        clear_summoning_sickness(&mut s, xu);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = crate::support::inspect::library_card(&s, 0, name);
        move_card(&mut s, card, ZoneType::Graveyard);
        let card = crate::support::inspect::now(&s, card);
        activate(&mut s, xu, 0);
        assert!(s.choose_target(Target::GraveyardCard(card)));
        settle(&mut s);
        let returned = s.battlefield_permanents_named(0, name)[0];
        // No entry counters and no entry trigger: the abilities never existed.
        assert_eq!(counters_of(&s, returned, CounterKind::PlusOnePlusOne), 0);
        assert_eq!(s.game().characteristics(ogre).power, 2);
        let types = s.game().characteristics(returned);
        assert!(
            types.subtypes.iter().any(|t| t.as_str() == "Skeleton"),
            "{name}"
        );
        assert!(!types.keywords.has(Keyword::Flying));
        // Abilities gained afterwards stay.
        exact_cast(&mut s, "Systems Override", &[returned]);
        settle(&mut s);
        assert!(s
            .game()
            .characteristics(returned)
            .keywords
            .has(Keyword::Haste));
    }
}

/// Syr Vondam grows for other creatures that die or are exiled, and its own
/// departure destroys something only at power 4 or more, as it last existed.
#[test]
fn exact_syr_vondam_reads_its_departing_power() {
    for (counters, zone) in [
        (0, ZoneType::Graveyard),
        (1, ZoneType::Exile),
        (2, ZoneType::Graveyard),
        (3, ZoneType::Exile),
    ] {
        let mut s = cohort(&["Syr Vondam, Sunstar Exemplar", "Gray Ogre", "Hill Giant"]);
        let syr = on_board(&mut s, "Syr Vondam, Sunstar Exemplar");
        set_counters(&mut s, syr, CounterKind::PlusOnePlusOne, counters);
        let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
        let victim_card = card_of(&s, victim);
        let syr_card = card_of(&s, syr);
        move_card(&mut s, syr_card, zone);
        s.game_mut().scenario_refresh_priority().unwrap();
        if !s.game().state.pending_triggers.is_empty() {
            s.pass_priority();
        }
        if counters >= 2 {
            assert!(s.choose_target(Target::Permanent(victim)), "{counters}");
        }
        settle(&mut s);
        let expected = if counters >= 2 {
            ZoneType::Graveyard
        } else {
            ZoneType::Battlefield
        };
        assert_eq!(zone_of(&s, victim_card), Some(expected), "{counters}");
    }
}

#[test]
fn exact_syr_vondam_counts_each_other_creature_you_lose() {
    let mut s = cohort(&[
        "Syr Vondam, Sunstar Exemplar",
        "Gray Ogre",
        "Hill Giant",
        "Pyroclasm",
    ]);
    let syr = on_board(&mut s, "Syr Vondam, Sunstar Exemplar");
    set_counters(&mut s, syr, CounterKind::PlusOnePlusOne, 2);
    on_board(&mut s, "Gray Ogre");
    on_board(&mut s, "Gray Ogre");
    let life = s.life(0);
    exact_cast(&mut s, "Pyroclasm", &[]);
    settle(&mut s);
    assert_eq!(counters_of(&s, syr, CounterKind::PlusOnePlusOne), 4);
    assert_eq!(s.life(0), life + 2);

    // Exile from the battlefield counts; exile from a graveyard does not.
    let giant = on_board(&mut s, "Hill Giant");
    let card = card_of(&s, giant);
    move_and_settle(&mut s, card, ZoneType::Exile);
    assert_eq!(counters_of(&s, syr, CounterKind::PlusOnePlusOne), 5);
    let dead = crate::support::inspect::library_card(&s, 0, "Hill Giant");
    move_card(&mut s, dead, ZoneType::Graveyard);
    let dead = crate::support::inspect::now(&s, dead);
    move_and_settle(&mut s, dead, ZoneType::Exile);
    assert_eq!(counters_of(&s, syr, CounterKind::PlusOnePlusOne), 5);
}

#[test]
fn exact_systems_override_charges_a_spacecraft_then_takes_ten() {
    for loading_zone in [false, true] {
        let mut s = cohort(&["Systems Override", "Wurmwall Sweeper", "Loading Zone"]);
        let ship = s.force_permanent_on_battlefield(1, "Wurmwall Sweeper");
        set_counters(&mut s, ship, CounterKind::Charge, 3);
        s.game_mut().state.permanents[ship].as_mut().unwrap().tapped = true;
        if loading_zone {
            on_board(&mut s, "Loading Zone");
        }
        exact_cast(&mut s, "Systems Override", &[ship]);
        settle(&mut s);
        let added = if loading_zone { 20 } else { 10 };
        assert_eq!(
            s.battlefield_permanents_named(0, "Wurmwall Sweeper"),
            [ship]
        );
        assert!(!tapped(&s, ship));
        assert_eq!(counters_of(&s, ship, CounterKind::Charge), 3 + added);
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(counters_of(&s, ship, CounterKind::Charge), 3 + added - 10);
        s.advance_to_active_step(1, StepKind::Main);
        assert_eq!(
            s.battlefield_permanents_named(1, "Wurmwall Sweeper"),
            [ship]
        );
    }
}

#[test]
fn exact_tractor_beam_holds_until_the_aura_leaves() {
    for name in ["Gray Ogre", "Wurmwall Sweeper"] {
        let mut s = cohort(&["Tractor Beam", name]);
        let host = s.force_permanent_on_battlefield(1, name);
        exact_cast(&mut s, "Tractor Beam", &[host]);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, name), [host]);
        assert!(tapped(&s, host));
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        assert!(tapped(&s, host), "no untap in its controller's untap step");
        let aura = s.battlefield_permanents_named(0, "Tractor Beam")[0];
        let aura = card_of(&s, aura);
        move_and_settle(&mut s, aura, ZoneType::Graveyard);
        assert_eq!(s.battlefield_permanents_named(1, name), [host]);
    }
}

/// The creatures are fixed as the trigger resolves and stay small through the
/// opponent's turn.
#[test]
fn exact_mouth_of_the_storm_shrinks_a_locked_set() {
    let mut s = cohort(&["Mouth of the Storm", "Gray Ogre"]);
    let mine = on_board(&mut s, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    exact_cast(&mut s, "Mouth of the Storm", &[]);
    settle(&mut s);
    let later = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(
        [mine, theirs, later].map(|id| s.game().characteristics(id).power),
        [2, -1, 2]
    );
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(theirs).power, -1);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(theirs).power, 2);
}

/// The departing permanent deals its mana value; an artifact counts too, and
/// the put is optional.
#[test]
fn exact_terminal_velocity_explodes_as_it_leaves() {
    for name in [Some("Hill Giant"), Some("Sol Ring"), None] {
        let mut s = cohort(&["Terminal Velocity", "Hill Giant", "Sol Ring", "Craw Wurm"]);
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let chosen = force_new_card_in_hand(&mut s, 0, name.unwrap_or("Hill Giant"));
        exact_cast(&mut s, "Terminal Velocity", &[]);
        for _ in 0..4 {
            if !offered_cards(&s).is_empty() {
                break;
            }
            s.pass_priority();
        }
        if name.is_none() {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
            assert_eq!(zone_of(&s, chosen), Some(ZoneType::Hand));
            continue;
        }
        select_card(&mut s, chosen);
        settle(&mut s);
        let name = name.unwrap();
        let put = s.battlefield_permanents_named(0, name)[0];
        assert!(s.game().characteristics(put).keywords.has(Keyword::Haste));
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(named(&s, 0, name), 0);
        // Hill Giant's 4 kills the 6/4 Wurm; Sol Ring's 1 only marks it.
        let damage = s.game().state.permanents[wurm]
            .as_ref()
            .map(|wurm| wurm.damage);
        assert_eq!(damage, (name == "Sol Ring").then_some(1));
    }
}

#[test]
fn exact_dockworker_drone_passes_on_every_counter() {
    let mut s = cohort(&["Dockworker Drone", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    exact_cast(&mut s, "Dockworker Drone", &[]);
    settle(&mut s);
    let drone = s.battlefield_permanents_named(0, "Dockworker Drone")[0];
    assert_eq!(counters_of(&s, drone, CounterKind::PlusOnePlusOne), 1);
    set_counters(&mut s, drone, CounterKind::Charge, 2);
    let card = card_of(&s, drone);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
    // The only legal target folds into the trigger.
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, ogre, CounterKind::Charge), 2);
}

/// "Until this leaves": the card returns when the source does, nothing is
/// exiled if the source left first, and a token never returns.
#[test]
fn exact_seam_rip_exiles_only_while_it_stays() {
    for gone_early in [false, true] {
        let mut s = cohort(&["Seam Rip", "Gray Ogre", "Sol Ring"]);
        s.force_permanent_on_battlefield(1, "Sol Ring");
        // The Ogre's mana value is 3, so the Ring is the only legal target.
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        let rip = crate::support::inspect::library_card(&s, 0, "Seam Rip");
        move_card(&mut s, rip, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        if gone_early {
            let rip = crate::support::inspect::now(&s, rip);
            move_card(&mut s, rip, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(named(&s, 1, "Gray Ogre"), 1);
        assert_eq!(named(&s, 1, "Sol Ring"), usize::from(gone_early));
        if !gone_early {
            let rip = crate::support::inspect::now(&s, rip);
            move_and_settle(&mut s, rip, ZoneType::Graveyard);
            assert_eq!(named(&s, 1, "Sol Ring"), 1);
        }
    }
}

/// The sweep takes every cheap artifact and creature; the activation buries
/// them for good, one Robot each, and sacrifices the Starcage.
#[test]
fn exact_pinnacle_starcage_turns_the_exiled_into_robots() {
    for bury in [false, true] {
        let mut s = cohort(&[
            "Pinnacle Starcage",
            "Sol Ring",
            "Dockworker Drone",
            "Hill Giant",
        ]);
        on_board(&mut s, "Sol Ring");
        s.force_permanent_on_battlefield(1, "Dockworker Drone");
        s.force_permanent_on_battlefield(1, "Hill Giant");
        exact_cast(&mut s, "Pinnacle Starcage", &[]);
        settle(&mut s);
        assert_eq!(named(&s, 0, "Sol Ring"), 0);
        assert_eq!(named(&s, 1, "Dockworker Drone"), 0);
        assert_eq!(named(&s, 1, "Hill Giant"), 1);
        let cage = s.battlefield_permanents_named(0, "Pinnacle Starcage")[0];
        if bury {
            s.set_player_mana_pool(0, "WWWWWWWW");
            activate(&mut s, cage, 0);
            settle(&mut s);
            assert_eq!(named(&s, 0, "Pinnacle Starcage"), 0);
            assert_eq!(named(&s, 0, "Robot Token"), 2);
            assert_eq!(named(&s, 0, "Sol Ring"), 0);
        } else {
            let object = card_of(&s, cage);
            move_and_settle(&mut s, object, ZoneType::Graveyard);
            assert_eq!(named(&s, 0, "Sol Ring"), 1);
            assert_eq!(named(&s, 1, "Dockworker Drone"), 1);
        }
    }
}

// Directed witnesses for the second cohort's Oracle rulings.

/// Activate Adagia's copy ability on `target` and resolve it.
fn rulings_adagia_copy(s: &mut Scenario, adagia: PermanentId, target: PermanentId) {
    activate(s, adagia, 2);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(target)));
    }
    settle(s);
}

fn rulings_other(s: &Scenario, name: &str, not: PermanentId) -> PermanentId {
    s.battlefield_permanents_named(0, name)
        .into_iter()
        .find(|&id| id != not)
        .unwrap_or_else(|| panic!("no second {name}"))
}

/// CR 707.2: the token takes copiable values only, from a card, from a token
/// and through an existing copy.
#[test]
fn rulings_adagia_copies_copiable_values_only() {
    let mut s = cohort(&["Adagia, Windswept Bastion", "Sol Ring", "Copy Artifact"]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    let ring = on_board(&mut s, "Sol Ring");
    set_counters(&mut s, ring, CounterKind::Charge, 3);
    s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = true;
    rulings_adagia_copy(&mut s, adagia, ring);
    let token = rulings_other(&s, "Sol Ring", ring);
    assert!(!tapped(&s, token));
    assert_eq!(counters_of(&s, token, CounterKind::Charge), 0);

    // The copied permanent is itself a copy of something else.
    let mut s = cohort(&["Adagia, Windswept Bastion", "Sol Ring", "Copy Artifact"]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let card = force_new_card_in_hand(&mut s, 0, "Copy Artifact");
    cast_card(&mut s, card);
    s.pass_priority();
    s.pass_priority();
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    let copy = s.battlefield_permanents_named(0, "Sol Ring")[0];
    rulings_adagia_copy(&mut s, adagia, copy);
    assert_eq!(named(&s, 0, "Sol Ring"), 2);

    // The copied permanent is a token: its creating effect's characteristics.
    let mut s = cohort(&[
        "Adagia, Windswept Bastion",
        "Wurmwall Sweeper",
        "Infinite Guideline Station",
    ]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    enter_and_settle(&mut s, "Infinite Guideline Station");
    let robot = s.battlefield_permanents_named(0, "Robot Token")[0];
    set_counters(&mut s, robot, CounterKind::PlusOnePlusOne, 2);
    rulings_adagia_copy(&mut s, adagia, robot);
    let token = rulings_other(&s, "Robot Token", robot);
    let view = s.game().characteristics(token);
    assert_eq!((view.power, view.toughness), (2, 2));
    assert!(view.is_creature());
}

/// The copy's own enter ability triggers.
#[test]
fn rulings_adagia_copy_runs_its_enter_ability() {
    let mut s = cohort(&["Adagia, Windswept Bastion", "Wurmwall Sweeper", "Gray Ogre"]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    let sweeper = on_board(&mut s, "Wurmwall Sweeper");
    pin_top(&mut s, &["Gray Ogre", "Gray Ogre"]);
    activate(&mut s, adagia, 2);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(sweeper)));
    }
    for _ in 0..6 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(offered_cards(&s).len(), 2, "surveil 2");

    // "Enters with" works for the token too.
    let mut s = cohort(&["Adagia, Windswept Bastion", "Dockworker Drone"]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    let drone = on_board(&mut s, "Dockworker Drone");
    rulings_adagia_copy(&mut s, adagia, drone);
    let token = rulings_other(&s, "Dockworker Drone", drone);
    assert_eq!(counters_of(&s, token, CounterKind::PlusOnePlusOne), 1);
}

/// Planet carries no intrinsic mana ability: Adagia makes only {W}.
#[test]
fn rulings_planet_subtype_grants_no_mana_ability() {
    let mut s = five_color_unfunded_setup(&["Adagia, Windswept Bastion"]);
    s.allow_priority_floats();
    let adagia = on_board(&mut s, "Adagia, Windswept Bastion");
    assert!(!offers_ability(&mut s, adagia, 1));
    assert!(!offers_ability(&mut s, adagia, 2));
    crate::support::play::tap_for_mana(&mut s, adagia);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &managym::state::mana::Mana::parse("W")
    );
}

/// A copied Aura may be attached to a hexproof creature: nothing is targeted.
#[test]
fn rulings_adagia_aura_host_may_have_hexproof() {
    let mut s = cohort(&[
        "Adagia, Windswept Bastion",
        "Pacifism",
        "Gray Ogre",
        "Survey Mechan",
    ]);
    let adagia = charged(&mut s, "Adagia, Windswept Bastion", 12);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mechan = s.force_permanent_on_battlefield(1, "Survey Mechan");
    let aura = force_new_card_in_hand(&mut s, 0, "Pacifism");
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let aura = s.battlefield_permanents_named(0, "Pacifism")[0];
    activate(&mut s, adagia, 2);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(aura)));
    }
    s.pass_priority();
    s.pass_priority();
    assert!(offered_targets(&s).contains(&Target::Permanent(mechan)));
    assert!(s.choose_target(Target::Permanent(mechan)));
    settle(&mut s);
    assert_eq!(named(&s, 0, "Pacifism"), 2);
}

/// A warp permanent exiled some other way is not castable from exile.
#[test]
fn rulings_warp_exiled_another_way_is_not_castable() {
    let mut s = cohort(&["All-Fates Stalker"]);
    let card = force_new_card_in_hand(&mut s, 0, "All-Fates Stalker");
    cast_printed_warp(&mut s, card);
    s.pass_priority();
    s.pass_priority();
    settle(&mut s);
    let stalker = s.battlefield_permanents_named(0, "All-Fates Stalker")[0];
    let object = card_of(&s, stalker);
    let exiled = move_card(&mut s, object, ZoneType::Exile);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    assert!(!castable(&mut s, exiled));
}

/// CR 202.3e: {X} is 0 outside the stack: in hand for Anticausal Vestige, on
/// the battlefield for Pinnacle Starcage and Seam Rip, and as last known for
/// Terminal Velocity.
#[test]
fn rulings_x_is_zero_in_mana_value() {
    let mut s = cohort(&["Anticausal Vestige", "Broodguard Elite", "Forest"]);
    for _ in 0..2 {
        on_board(&mut s, "Forest");
    }
    let vestige = on_board(&mut s, "Anticausal Vestige");
    let vestige = card_of(&s, vestige);
    let elite = force_new_card_in_hand(&mut s, 0, "Broodguard Elite");
    move_card(&mut s, vestige, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    assert!(offered_cards(&s).contains(&elite));

    for name in ["Pinnacle Starcage", "Seam Rip"] {
        let mut s = cohort(&[name, "Broodguard Elite"]);
        let elite = s.force_permanent_on_battlefield(1, "Broodguard Elite");
        set_counters(&mut s, elite, CounterKind::PlusOnePlusOne, 5);
        let card = crate::support::inspect::library_card(&s, 0, name);
        move_card(&mut s, card, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        settle(&mut s);
        assert_eq!(named(&s, 1, "Broodguard Elite"), 0, "{name}");
    }

    let mut s = cohort(&["Terminal Velocity", "Broodguard Elite", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let elite = force_new_card_in_hand(&mut s, 0, "Broodguard Elite");
    exact_cast(&mut s, "Terminal Velocity", &[]);
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    select_card(&mut s, elite);
    for _ in 0..3 {
        settle(&mut s);
    }
    assert_eq!(named(&s, 0, "Broodguard Elite"), 0);
    assert_eq!(s.game().state.permanents[wurm].as_ref().unwrap().damage, 2);
}

/// Cast `name` with X = 1 and return it on the battlefield.
fn rulings_counter_source(s: &mut Scenario, name: &str) -> PermanentId {
    if name == "Broodguard Elite" {
        let source = on_board(s, name);
        set_counters(s, source, CounterKind::PlusOnePlusOne, 1);
        source
    } else {
        exact_cast(s, name, &[]);
        settle(s);
        s.battlefield_permanents_named(0, name)[0]
    }
}

/// CR 704.3: -1/-1 counters that kill the source leave with it, beside every
/// +1/+1 counter. Caradora makes the unannihilated +1/+1 counters visible.
#[test]
fn rulings_lethal_minus_counters_pass_on_with_the_plus_counters() {
    for name in ["Broodguard Elite", "Dockworker Drone"] {
        let mut s = cohort(&[name, "Hill Giant", "Caradora, Heart of Alacria"]);
        let source = rulings_counter_source(&mut s, name);
        let giant = on_board(&mut s, "Hill Giant");
        on_board(&mut s, "Caradora, Heart of Alacria");
        set_counters(&mut s, source, CounterKind::MinusOneMinusOne, 2);
        s.game_mut().scenario_refresh_priority().unwrap();
        for _ in 0..4 {
            if s.game().state.stack_objects.is_empty() {
                s.pass_priority();
            }
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::Permanent(giant)));
            }
        }
        settle(&mut s);
        assert_eq!(named(&s, 0, name), 0, "{name}");
        // One +1/+1 becomes two under Caradora; both -1/-1 arrive too.
        let view = s.game().characteristics(giant);
        assert_eq!((view.power, view.toughness), (3, 3), "{name}");
    }
}

/// CR 707.10: a copy of Dyadrine was not cast, so no mana was spent on it.
#[test]
fn rulings_dyadrine_copy_spent_no_mana() {
    use managym::state::ability::{CopyTargets, Effect, ObjectSelector, TargetSpec};
    let mut s = cohort(&["Dyadrine, Synthesis Amalgam", "Unsummon"]);
    let card = force_new_card_in_hand(&mut s, 0, "Dyadrine, Synthesis Amalgam");
    cast_card(&mut s, card);
    choose_mode(&mut s, 2);
    let original = top_spell(&s).object;
    let copier = force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.game_mut().state[copier].spell_effects = vec![Effect::CopySpell {
        what: ObjectSelector::target(TargetSpec::spell()),
        exceptions: Vec::new(),
        targets: CopyTargets::MayChooseNew,
    }]
    .into();
    cast_card(&mut s, copier);
    assert!(s.choose_target(Target::StackSpell(original)));
    crate::support::play::resolve_top(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 0);
    crate::support::play::resolve_top(&mut s);
    let copy = s.battlefield_permanents_named(0, "Dyadrine, Synthesis Amalgam")[0];
    assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 0);
}

/// The counters follow the mana paid, not X or the mana value: a reduction
/// lowers them, a free cast gives none and a counter tax adds none.
#[test]
fn rulings_dyadrine_counts_only_mana_paid_to_cast() {
    // The Earth Crystal: {1} off, then twice the four mana actually spent.
    let mut s = cohort(&["Dyadrine, Synthesis Amalgam", "The Earth Crystal"]);
    on_board(&mut s, "The Earth Crystal");
    let card = force_new_card_in_hand(&mut s, 0, "Dyadrine, Synthesis Amalgam");
    cast_card(&mut s, card);
    choose_mode(&mut s, 3);
    assert_eq!(top_spell(&s).spent.total(), 4);
    settle(&mut s);
    let dyadrine = s.battlefield_permanents_named(0, "Dyadrine, Synthesis Amalgam")[0];
    assert_eq!(counters_of(&s, dyadrine, CounterKind::PlusOnePlusOne), 8);

    let mut s = cohort(&["Dyadrine, Synthesis Amalgam", "Omniscience"]);
    on_board(&mut s, "Omniscience");
    let card = force_new_card_in_hand(&mut s, 0, "Dyadrine, Synthesis Amalgam");
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::command(&mut s, |a| {
        matches!(a, Action::CastSpell {
            object, route: Some(managym::flow::cast_permission::PlayRoute::Static { .. }), ..
        } if *object == card)
    });
    crate::support::play::pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 0);
    crate::support::play::resolve_top(&mut s);
    settle(&mut s);
    let dyadrine = s.battlefield_permanents_named(0, "Dyadrine, Synthesis Amalgam")[0];
    assert_eq!(counters_of(&s, dyadrine, CounterKind::PlusOnePlusOne), 0);

    let mut s = cohort(&["Dyadrine, Synthesis Amalgam", "Geistlight Snare"]);
    let card = force_new_card_in_hand(&mut s, 0, "Dyadrine, Synthesis Amalgam");
    cast_card(&mut s, card);
    choose_mode(&mut s, 1);
    let spell = top_spell(&s).object;
    s.pass_priority();
    let counter = force_new_card_in_hand(&mut s, 1, "Geistlight Snare");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    crate::support::play::resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    crate::support::play::resolve_top(&mut s);
    settle(&mut s);
    let dyadrine = s.battlefield_permanents_named(0, "Dyadrine, Synthesis Amalgam")[0];
    assert_eq!(counters_of(&s, dyadrine, CounterKind::PlusOnePlusOne), 3);
}

/// The extra token is created the same way: tapped Robots stay tapped.
#[test]
fn rulings_exalted_sunborn_extra_tokens_are_tapped_too() {
    let mut s = cohort(&["Infinite Guideline Station", "Exalted Sunborn"]);
    on_board(&mut s, "Exalted Sunborn");
    enter_and_settle(&mut s, "Infinite Guideline Station");
    let robots = s.battlefield_permanents_named(0, "Robot Token");
    assert_eq!(robots.len(), 2);
    assert!(robots.iter().all(|&robot| tapped(&s, robot)));
}

/// Haliya reads life gained, whatever the total did afterwards.
#[test]
fn rulings_haliya_counts_life_gained_not_the_total() {
    let mut s = cohort(&["Haliya, Guided by Light", "Gray Ogre", "Lightning Strike"]);
    on_board(&mut s, "Haliya, Guided by Light");
    for _ in 0..3 {
        enter_and_settle(&mut s, "Gray Ogre");
    }
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Strike");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    s.assert_life(0, 20);
    let before = hand(&s, 0).len();
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

/// CR 616.1: the permanents' controller orders Loading Zone against Caradora.
#[test]
fn rulings_loading_zone_controller_orders_counter_modifiers() {
    for first in [0, 1] {
        let mut s = cohort(&[
            "Loading Zone",
            "Caradora, Heart of Alacria",
            "Drix Fatemaker",
            "Gray Ogre",
        ]);
        on_board(&mut s, "Loading Zone");
        on_board(&mut s, "Caradora, Heart of Alacria");
        let ogre = on_board(&mut s, "Gray Ogre");
        enter_until_target(&mut s, "Drix Fatemaker");
        assert!(s.choose_target(Target::Permanent(ogre)));
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
        s.step_action(first);
        settle(&mut s);
        assert_eq!(
            counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
            if first == 0 { 3 } else { 4 },
        );
    }
}

/// A creature that enters with counters enters with twice that many.
#[test]
fn rulings_loading_zone_doubles_entry_counters() {
    let mut s = cohort(&["Loading Zone", "Dockworker Drone"]);
    on_board(&mut s, "Loading Zone");
    exact_cast(&mut s, "Dockworker Drone", &[]);
    settle(&mut s);
    let drone = s.battlefield_permanents_named(0, "Dockworker Drone")[0];
    assert_eq!(counters_of(&s, drone, CounterKind::PlusOnePlusOne), 2);
}

/// CR 701.10: the amount doubled is fixed as the effect begins to apply.
#[test]
fn rulings_mightform_double_is_fixed_when_it_applies() {
    let mut s = cohort(&["Mightform Harmonizer", "Gray Ogre", "Forest"]);
    on_board(&mut s, "Mightform Harmonizer");
    let ogre = on_board(&mut s, "Gray Ogre");
    enter_until_target(&mut s, "Forest");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    until_end_of_turn(&mut s, ogre, Modification::pump(1, 0));
    assert_eq!(s.game().characteristics(ogre).power, 5);
}

/// The Emissary's trigger is its own object: countering the spell that caused
/// it does not stop the Drone.
#[test]
fn rulings_pinnacle_emissary_trigger_survives_a_countered_spell() {
    let mut s = cohort(&["Pinnacle Emissary", "All-Fates Scroll", "Counterspell"]);
    on_board(&mut s, "Pinnacle Emissary");
    let scroll = force_new_card_in_hand(&mut s, 0, "All-Fates Scroll");
    cast_card(&mut s, scroll);
    let spell = s.game().state.zones.successor(scroll).unwrap_or(scroll);
    s.pass_priority();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    assert_eq!(named(&s, 0, "All-Fates Scroll"), 0);
    assert_eq!(named(&s, 0, "Drone Token"), 1);
}

/// A Starcage that leaves before its enter trigger resolves exiles nothing.
#[test]
fn rulings_starcage_gone_early_exiles_nothing() {
    let mut s = cohort(&["Pinnacle Starcage", "Sol Ring"]);
    on_board(&mut s, "Sol Ring");
    let cage = crate::support::inspect::library_card(&s, 0, "Pinnacle Starcage");
    move_card(&mut s, cage, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    let cage = crate::support::inspect::now(&s, cage);
    move_card(&mut s, cage, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Sol Ring"), 1);
}

/// Exiling a host sends its Aura to the graveyard and drops its counters; a
/// token has mana value 0, is exiled and never returns.
#[test]
fn rulings_starcage_sheds_attachments_counters_and_tokens() {
    let mut s = cohort(&[
        "Pinnacle Starcage",
        "Pacifism",
        "Llanowar Elves",
        "Infinite Guideline Station",
    ]);
    let elves = on_board(&mut s, "Llanowar Elves");
    set_counters(&mut s, elves, CounterKind::PlusOnePlusOne, 2);
    let aura = force_new_card_in_hand(&mut s, 0, "Pacifism");
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(elves)));
    settle(&mut s);
    enter_and_settle(&mut s, "Infinite Guideline Station");
    let tokens = named(&s, 0, "Robot Token");
    assert!(tokens > 0);
    exact_cast(&mut s, "Pinnacle Starcage", &[]);
    for _ in 0..3 {
        settle(&mut s);
    }
    assert_eq!(named(&s, 0, "Llanowar Elves"), 0);
    assert_eq!(named(&s, 0, "Robot Token"), 0);
    assert_eq!(named(&s, 0, "Pacifism"), 0);
    let aura = crate::support::inspect::now(&s, aura);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    let cage = s.battlefield_permanents_named(0, "Pinnacle Starcage")[0];
    let cage = card_of(&s, cage);
    move_and_settle(&mut s, cage, ZoneType::Graveyard);
    let elves = s.battlefield_permanents_named(0, "Llanowar Elves")[0];
    assert_eq!(counters_of(&s, elves, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(named(&s, 0, "Robot Token"), 0);
}

/// Cards played with the Technician's permission keep their costs and timing.
#[test]
fn rulings_possibility_technician_keeps_costs_and_timing() {
    for name in ["Forest", "Gray Ogre"] {
        let mut s = cohort(&["Possibility Technician", name]);
        let top = pin_top(&mut s, &[name])[0];
        enter_and_settle(&mut s, "Possibility Technician");
        let exiled = s.game().state.zones.successor(top).unwrap();
        let offered = |s: &Scenario| {
            has_action(s, |a| {
                matches!(a, Action::PlayLand { object, .. } if *object == exiled)
                    || matches!(a, Action::CastSpell { object, .. } if *object == exiled)
            })
        };
        assert!(offered(&s), "{name}");
        if name == "Gray Ogre" {
            s.set_player_mana_pool(0, "");
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(!offered(&s), "unpayable");
            s.set_player_mana_pool(0, "20RRRR");
        }
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        s.set_player_mana_pool(0, "20RRRR");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!offered(&s), "{name} outside a main phase");
    }
}

/// An Aura returned without being cast stays where it is with no legal host,
/// and Seam Rip's returns to a host its owner chooses, hexproof included.
#[test]
fn rulings_returned_auras_choose_a_host_or_stay() {
    let mut s = cohort(&["Rescue Skiff", "Pacifism"]);
    let aura = force_new_card_in_hand(&mut s, 0, "Pacifism");
    let aura = move_card(&mut s, aura, ZoneType::Graveyard);
    enter_and_settle(&mut s, "Rescue Skiff");
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));

    for host in [true, false] {
        let mut s = cohort(&[
            "Seam Rip",
            "Pacifism",
            "Gray Ogre",
            "Survey Mechan",
            "Disenchant",
        ]);
        // Player 0 owns the Aura; player 1's Seam Rip takes it.
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let aura = force_new_card_in_hand(&mut s, 0, "Pacifism");
        cast_card(&mut s, aura);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        let aura = s.battlefield_permanents_named(0, "Pacifism")[0];
        let aura = card_of(&s, aura);
        let rip = crate::support::inspect::library_card(&s, 1, "Seam Rip");
        move_card(&mut s, rip, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        settle(&mut s);
        assert_eq!(named(&s, 0, "Pacifism"), 0);
        let exiled = s.game().state.zones.successor(aura).unwrap();
        let mechan = host.then(|| s.force_permanent_on_battlefield(1, "Survey Mechan"));
        if !host {
            let card = card_of(&s, ogre);
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        let rip = s.battlefield_permanents_named(1, "Seam Rip")[0];
        exact_cast(&mut s, "Disenchant", &[rip]);
        if let Some(mechan) = mechan {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert_eq!(s.action_space().player, Some(PlayerId(0)));
            assert!(s.choose_target(Target::Permanent(mechan)));
            settle(&mut s);
            assert_eq!(named(&s, 0, "Pacifism"), 1);
        } else {
            settle(&mut s);
            assert_eq!(named(&s, 0, "Pacifism"), 0);
            assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
        }
    }
}

/// Each additional trigger takes its own targets.
#[test]
fn rulings_vocalist_instances_choose_targets_separately() {
    let mut s = cohort(&[
        "Starfield Vocalist",
        "Drix Fatemaker",
        "Gray Ogre",
        "Hill Giant",
    ]);
    on_board(&mut s, "Starfield Vocalist");
    let ogre = on_board(&mut s, "Gray Ogre");
    let giant = on_board(&mut s, "Hill Giant");
    enter_until_target(&mut s, "Drix Fatemaker");
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    for id in [ogre, giant] {
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 1);
    }
}

/// Entry replacements ("enters with", "as it enters") are not triggers.
#[test]
fn rulings_vocalist_leaves_entry_replacements_alone() {
    let mut s = cohort(&["Starfield Vocalist", "Dockworker Drone", "Clone"]);
    on_board(&mut s, "Starfield Vocalist");
    exact_cast(&mut s, "Dockworker Drone", &[]);
    settle(&mut s);
    let drone = s.battlefield_permanents_named(0, "Dockworker Drone")[0];
    assert_eq!(counters_of(&s, drone, CounterKind::PlusOnePlusOne), 1);
    let clone = force_new_card_in_hand(&mut s, 0, "Clone");
    cast_card(&mut s, clone);
    s.pass_priority();
    s.pass_priority();
    assert!(s.choose_target(Target::Permanent(drone)));
    settle(&mut s);
    assert_eq!(named(&s, 0, "Dockworker Drone"), 2);
    for id in s.battlefield_permanents_named(0, "Dockworker Drone") {
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 1);
    }
}

/// CR 601.2f: the price is fixed before mana abilities, even when paying it
/// removes a land name.
#[test]
fn rulings_survey_mechan_price_is_locked_before_mana_abilities() {
    use managym::state::{ability::PaymentCost, card::ActivatedAbilityDefinition, mana::Mana};
    let mut s = five_color_unfunded_setup(&["Survey Mechan", "Evolving Wilds"]);
    let mechan = on_board(&mut s, "Survey Mechan");
    for name in ["Island", "Swamp", "Forest", "Mountain"] {
        s.force_permanent_on_battlefield(0, name);
    }
    let land = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    let object = card_of(&s, land);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![managym::state::ability::Effect::add_mana(Mana::parse("C"))],
        ..Default::default()
    }];
    s.allow_priority_floats();
    // Five names leave {5}: one floating, three Islands' worth and the Wilds.
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, mechan, 0);
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    // Nobody else acts while the cost is being paid.
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::PassPriority { .. }
    )));
    let before = hand(&s, 1).len();
    crate::support::play::command(
        &mut s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == land),
    );
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), before + 3);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    assert_eq!(named(&s, 0, "Survey Mechan"), 0);
}

/// The Voidborn sees an artifact creature and a creature that die beside it.
#[test]
fn rulings_voidborn_sees_artifacts_dying_with_it() {
    let mut s = cohort(&[
        "Susurian Voidborn",
        "Hullcarver",
        "Gray Ogre",
        "Day of Judgment",
    ]);
    for name in ["Susurian Voidborn", "Hullcarver", "Gray Ogre"] {
        on_board(&mut s, name);
    }
    exact_cast(&mut s, "Day of Judgment", &[]);
    for _ in 0..4 {
        settle(&mut s);
    }
    s.assert_life(0, 23);
    s.assert_life(1, 17);
}

/// CR 608.2b: an illegal opponent means no life is gained either.
#[test]
fn rulings_voidborn_illegal_opponent_gains_nothing() {
    let mut s = cohort(&["Susurian Voidborn", "Crystal Barricade"]);
    let voidborn = on_board(&mut s, "Susurian Voidborn");
    let object = card_of(&s, voidborn);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    assert!(!s.game().state.stack_objects.is_empty());
    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 20);
}

/// The animated Vehicle is 2/2, was not crewed, and stays 2/2 once crewed.
#[test]
fn rulings_labship_animation_is_not_crewing() {
    let mut s = cohort(&[
        "Synthesizer Labship",
        "Smuggler's Copter",
        "Veteran Motorist",
    ]);
    charged(&mut s, "Synthesizer Labship", 2);
    let motorist = on_board(&mut s, "Veteran Motorist");
    let copter = on_board(&mut s, "Smuggler's Copter");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(copter)));
    settle(&mut s);
    let size = |s: &Scenario| {
        let view = s.game().characteristics(copter);
        (view.power, view.toughness)
    };
    assert_eq!(size(&s), (2, 2), "no crew trigger");
    clear_summoning_sickness(&mut s, motorist);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, copter, 0);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert!(tapped(&s, motorist));
    // The Motorist's +1/+1 applies to the 2/2, not the printed 3/3.
    assert_eq!(size(&s), (3, 3));
}

/// CR 613.4b: the 2/2 replaces an earlier base size and counters still apply;
/// reaching a station threshold does not restore the printed size, a later
/// setter wins, and the artifact may attack at once.
#[test]
fn rulings_labship_base_size_layers() {
    let animate = |s: &mut Scenario, target: PermanentId| {
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        pass_until(s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(s);
    };
    let size = |s: &Scenario, id| {
        let view = s.game().characteristics(id);
        (view.power, view.toughness)
    };
    let mut s = cohort(&["Synthesizer Labship", "Rescue Skiff"]);
    charged(&mut s, "Synthesizer Labship", 2);
    let skiff = on_board(&mut s, "Rescue Skiff");
    clear_summoning_sickness(&mut s, skiff);
    animate(&mut s, skiff);
    set_counters(&mut s, skiff, CounterKind::Charge, 10);
    assert_eq!(size(&s, skiff), (2, 2));
    until_end_of_turn(
        &mut s,
        skiff,
        Modification::SetBasePt {
            power: 4.into(),
            toughness: 4.into(),
        },
    );
    assert_eq!(size(&s, skiff), (4, 4));

    let mut s = cohort(&["Synthesizer Labship", "Sol Ring"]);
    charged(&mut s, "Synthesizer Labship", 2);
    let ring = on_board(&mut s, "Sol Ring");
    clear_summoning_sickness(&mut s, ring);
    animate(&mut s, ring);
    attack(&mut s, ring);
    assert!(tapped(&s, ring));
}

/// "One or more other creatures" leaving with Syr Vondam each trigger it.
#[test]
fn rulings_syr_vondam_sees_creatures_leaving_with_it() {
    let mut s = cohort(&[
        "Syr Vondam, Sunstar Exemplar",
        "Gray Ogre",
        "Hill Giant",
        "Day of Judgment",
    ]);
    for name in ["Syr Vondam, Sunstar Exemplar", "Gray Ogre", "Hill Giant"] {
        on_board(&mut s, name);
    }
    exact_cast(&mut s, "Day of Judgment", &[]);
    for _ in 0..4 {
        settle(&mut s);
    }
    s.assert_life(0, 22);
}

/// A returned permanent loses "enters tapped" before it can apply.
#[test]
fn rulings_xu_ifit_return_does_not_enter_tapped() {
    let mut s = cohort(&["Xu-Ifit, Osteoharmonist", "Diregraf Ghoul"]);
    let xu = on_board(&mut s, "Xu-Ifit, Osteoharmonist");
    clear_summoning_sickness(&mut s, xu);
    let ghoul = crate::support::inspect::library_card(&s, 0, "Diregraf Ghoul");
    let ghoul = move_card(&mut s, ghoul, ZoneType::Graveyard);
    activate(&mut s, xu, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::GraveyardCard(ghoul)));
    }
    settle(&mut s);
    let ghoul = s.battlefield_permanents_named(0, "Diregraf Ghoul")[0];
    assert!(!tapped(&s, ghoul));
}

/// CR 603.2d: Brave Brawler entering with Metallic Mimic's counter causes
/// Invisible Woman's counter trigger by the counter, not by entering, so
/// Vocalist does not repeat it.
#[test]
fn warp_starfield_vocalist_ignores_a_counter_trigger_during_an_entry() {
    for vocalist in [false, true] {
        let mut s = cohort(&[
            "Starfield Vocalist",
            "Invisible Woman, Sue Storm",
            "Metallic Mimic",
            "Brave Brawler",
        ]);
        s.set_player_mana_pool(0, "WW");
        let mimic = force_new_card_in_hand(&mut s, 0, "Metallic Mimic");
        cast_card(&mut s, mimic);
        s.pass_priority();
        s.pass_priority();
        crate::support::play::choose_entry_value(&mut s, "Hero");
        settle(&mut s);
        on_board(&mut s, "Invisible Woman, Sue Storm");
        if vocalist {
            on_board(&mut s, "Starfield Vocalist");
        }
        enter_and_settle(&mut s, "Brave Brawler");
        for _ in 0..4 {
            settle(&mut s);
        }
        assert_eq!(named(&s, 0, "Wall Token"), 1, "vocalist={vocalist}");
    }
}

/// Chocobo repeats only what a land or Bird entering caused: a Forest
/// entering in the same batch as a token does not repeat "one or more tokens
/// enter". No catalog effect puts both in at once, so the two real entries are
/// recorded with no watcher out and then committed together.
#[test]
fn warp_traveling_chocobo_ignores_a_land_beside_the_token() {
    use managym::flow::event::GameEvent;
    let mut s = cohort(&[
        "Traveling Chocobo",
        "Mister Fantastic, Reed Richards",
        "Dragon Fodder",
        "Forest",
    ]);
    s.game_mut().drain_events();
    s.game_mut()
        .create_token("token.goblin_1_1_r", PlayerId(0))
        .unwrap();
    let forest = crate::support::inspect::library_card(&s, 0, "Forest");
    move_card(&mut s, forest, ZoneType::Battlefield);
    let entries: Vec<_> = s
        .game_mut()
        .drain_events()
        .into_iter()
        .filter(|event| {
            matches!(
                event,
                GameEvent::CardMoved {
                    to: ZoneType::Battlefield,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(entries.len(), 2);

    on_board(&mut s, "Traveling Chocobo");
    on_board(&mut s, "Mister Fantastic, Reed Richards");
    let before = hand(&s, 0).len();
    s.game_mut().state.pending_events.extend(entries);
    // Any zone change commits what is pending.
    let fodder = crate::support::inspect::library_card(&s, 0, "Dragon Fodder");
    move_card(&mut s, fodder, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    for _ in 0..4 {
        settle(&mut s);
    }
    assert_eq!(hand(&s, 0).len(), before + 1);
}

/// Quantum Riddler on the battlefield under player 0, whose hand is then the
/// named cards.
fn riddler_with_hand(deck: &[&str], held: &[&str]) -> Scenario {
    let mut s = cohort(deck);
    on_board(&mut s, "Quantum Riddler");
    s.game_mut().scenario_clear_hand(PlayerId(0));
    for name in held {
        force_new_card_in_hand(&mut s, 0, name);
    }
    s
}

fn held(s: &Scenario, name: &str) -> managym::state::game_object::ObjectId {
    hand(s, 0)
        .into_iter()
        .find(|&card| crate::support::inspect::current_object(s, card).name == name)
        .unwrap_or_else(|| panic!("{name} is not in hand"))
}

/// "Each player draws": only Riddler's controller draws extra, and their hand
/// is read as the draw happens, after the spell has left it.
#[test]
fn draw_instruction_riddler_reads_the_hand_as_an_each_player_draw_happens() {
    let mut s = riddler_with_hand(
        &["Quantum Riddler", "Prosperity", "Gray Ogre"],
        &["Prosperity", "Gray Ogre"],
    );
    let theirs = hand(&s, 1).len();
    let prosperity = held(&s, "Prosperity");
    cast_card(&mut s, prosperity);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 1);
    }
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 3, "the Ogre and two drawn");
    assert_eq!(hand(&s, 1).len(), theirs + 1);
}

/// "Cards drawn this way" counts the card Riddler adds.
#[test]
fn draw_instruction_riddler_extra_card_was_drawn_this_way() {
    let mut s = riddler_with_hand(
        &["Quantum Riddler", "Rise of the Deathbringer"],
        &["Rise of the Deathbringer"],
    );
    let rise = held(&s, "Rise of the Deathbringer");
    cast_card(&mut s, rise);
    choose_mode(&mut s, 0);
    settle(&mut s);
    // Riddler's 4 power draws four, plus one.
    assert_eq!(hand(&s, 0).len(), 5);
    s.assert_life(0, 15);
}

/// CR 121.4, 704.5b: the added card is a real draw from an empty library.
#[test]
fn draw_instruction_riddler_extra_draw_can_empty_the_library() {
    let mut s = riddler_with_hand(&["Quantum Riddler", "Gray Ogre"], &[]);
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    for card in crate::support::inspect::library(&s, 0) {
        if card != top {
            move_card(&mut s, card, ZoneType::Exile);
        }
    }
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert_eq!(hand(&s, 0).len(), 1);
    assert!(s.game().state.players[0].drew_when_empty);
}

/// A fork taken between the instruction's two draws finishes the same way,
/// and neither side applies Riddler a second time.
#[test]
fn draw_instruction_riddler_survives_a_fork_between_its_draws() {
    use managym::search_state::witness;
    let mut s = riddler_with_hand(
        &[
            "Quantum Riddler",
            "Bard, King of Dale",
            "Eruth, Tormented Prophet",
            "Prosperity",
        ],
        &["Prosperity"],
    );
    on_board(&mut s, "Bard, King of Dale");
    on_board(&mut s, "Eruth, Tormented Prophet");
    s.game_mut().scenario_clear_hand(PlayerId(1));
    let prosperity = held(&s, "Prosperity");
    cast_card(&mut s, prosperity);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 1);
    }
    // Each of the two draws asks whether Bard or Eruth applies first.
    let bard = |s: &Scenario| {
        let frame = s.game().semantic_decision_frame().unwrap();
        frame
            .offers
            .iter()
            .position(|offer| offer.label.contains("Bard"))
    };
    for _ in 0..8 {
        if bard(&s).is_some() {
            break;
        }
        s.pass_priority();
    }
    let exiled = |s: &Scenario| s.game().state.zones.size(ZoneType::Exile, PlayerId(0));
    let before = exiled(&s);
    let first = bard(&s).expect("the first draw asks for an order");
    s.step_action(first);
    let second = bard(&s).expect("the second draw asks too");
    assert!(exiled(&s) > before, "the first draw is already done");
    let mut fork = s.clone();
    {
        use managym::agent::{
            observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
        };
        // The pending order choice projects for the policy encoder.
        let observation = Observation::for_player(s.game(), PlayerId(0));
        InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
    }
    assert_eq!(witness(fork.game()), witness(s.game()));
    s.step_action(second);
    fork.step_action(second);
    assert_eq!(witness(fork.game()), witness(s.game()));
    // Two draws, each doubled by Bard, each of those exiling two to Eruth.
    assert_eq!(exiled(&s) - before, 8);
    assert!(hand(&s, 0).is_empty());
}

/// Exile a warped creature at the end step and return to its owner's next
/// main phase.
fn warp_then_wait(s: &mut Scenario, name: &str) -> managym::state::game_object::ObjectId {
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    let card = force_new_card_in_hand(s, 0, name);
    cast_printed_warp(s, card);
    let entered = resolve_cast(s);
    s.advance_to_step(StepKind::End);
    settle(s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let exiled = s.game().state.zones.successor(entered).unwrap();
    assert_eq!(zone_of(s, exiled), Some(ZoneType::Exile));
    exiled
}

fn full_bore(s: &mut Scenario, creature: PermanentId) {
    s.set_player_mana_pool(0, "R");
    let bore = force_new_card_in_hand(s, 0, "Full Bore");
    cast_card(s, bore);
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(s);
}

/// CR 400.7d: the recast from exile was not a warp cast, and a countered warp
/// spell's card carries nothing to a later arrival.
#[test]
fn keyword_full_bore_forgets_an_earlier_warp() {
    let mut s = cohort(&["Full Bore", "Weftstalker Ardent"]);
    let exiled = warp_then_wait(&mut s, "Weftstalker Ardent");
    s.set_player_mana_pool(0, "20RRRR");
    cast_card(&mut s, exiled);
    let entered = resolve_cast(&mut s);
    let creature = s.game().state.permanent_of(entered).unwrap();
    full_bore(&mut s, creature);
    assert_eq!(s.game().characteristics(creature).power, 5);
    assert!(!keywords(&s, creature).has(Keyword::Trample));
    assert!(!keywords(&s, creature).has(Keyword::Haste));

    let mut s = cohort(&["Full Bore", "Weftstalker Ardent", "Unravel"]);
    let card = force_new_card_in_hand(&mut s, 0, "Weftstalker Ardent");
    cast_printed_warp(&mut s, card);
    let spell = top_spell(&s).object;
    s.pass_priority();
    let unravel = force_new_card_in_hand(&mut s, 1, "Unravel");
    cast_card(&mut s, unravel);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    let card = s.game().state.zones.successor(spell).unwrap();
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    let returned = move_card(&mut s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    let creature = s.game().state.permanent_of(returned).unwrap();
    full_bore(&mut s, creature);
    assert!(!keywords(&s, creature).has(Keyword::Trample));
}

/// Mm'menon and `count` Hullcarvers (a deck holds four), ready to tap.
fn mmmenon_helpers(s: &mut Scenario, count: usize) -> Vec<PermanentId> {
    assert!(count <= 4);
    on_board(s, "Mm'menon, the Right Hand");
    (0..count)
        .map(|_| {
            let carver = on_board(s, "Hullcarver");
            clear_summoning_sickness(s, carver);
            carver
        })
        .collect()
}

#[test]
fn cost_mmmenon_mana_pays_for_a_warp_card_recast_from_exile() {
    let mut s = cohort(&[
        "Mm'menon, the Right Hand",
        "Mechanozoa",
        "Hullcarver",
        "My Precious",
    ]);
    let exiled = warp_then_wait(&mut s, "Mechanozoa");
    s.set_player_mana_pool(0, "");
    let mut helpers = mmmenon_helpers(&mut s, 4);
    assert!(!castable(&mut s, exiled), "four of six");
    for _ in 0..2 {
        helpers.push(on_board(&mut s, "My Precious"));
    }
    assert!(castable(&mut s, exiled));
    cast_card(&mut s, exiled);
    assert_eq!(top_spell(&s).spent.total(), 6);
    assert!(helpers.iter().all(|&carver| tapped(&s, carver)));
}

/// A resolving "unless its controller pays" is not casting a spell.
#[test]
fn cost_mmmenon_mana_cannot_pay_a_resolving_cost() {
    for islands in [0, 2] {
        let mut s = cost_board(&[
            "Mm'menon, the Right Hand",
            "Hullcarver",
            "Spell Pierce",
            "Think Twice",
            "Island",
        ]);
        let helpers = mmmenon_helpers(&mut s, 2);
        for _ in 0..islands {
            s.force_permanent_on_battlefield(0, "Island");
        }
        s.set_player_mana_pool(0, "UU");
        let think = force_new_card_in_hand(&mut s, 0, "Think Twice");
        cast_card(&mut s, think);
        let spell = top_spell(&s).object;
        s.pass_priority();
        s.set_player_mana_pool(1, "U");
        let pierce = force_new_card_in_hand(&mut s, 1, "Spell Pierce");
        cast_card(&mut s, pierce);
        assert!(s.choose_target(Target::StackSpell(spell)));
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        let choices = s.action_space().actions.len();
        assert_eq!(choices, 1 + usize::from(islands > 0), "islands={islands}");
        assert!(helpers.iter().all(|&carver| !tapped(&s, carver)));
    }
}

/// Mana already floating keeps its restriction after Mm'menon leaves.
#[test]
fn cost_mmmenon_floating_mana_stays_restricted_after_mmmenon_leaves() {
    let mut s = cost_board(&[
        "Mm'menon, the Right Hand",
        "Hullcarver",
        "Think Twice",
        "Sol Ring",
    ]);
    s.allow_priority_floats();
    let helpers = mmmenon_helpers(&mut s, 3);
    for &carver in &helpers {
        activate(&mut s, carver, 0);
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(&mut s, 0);
        }
    }
    let mmmenon = crate::support::inspect::permanent_named(&s, "Mm'menon, the Right Hand");
    let card = crate::support::inspect::card_of(&s, mmmenon);
    move_card(&mut s, card, ZoneType::Graveyard);
    let in_hand = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    assert!(!castable(&mut s, in_hand));
    let think = force_new_card_in_hand(&mut s, 0, "Think Twice");
    let think = move_card(&mut s, think, ZoneType::Graveyard);
    assert!(castable(&mut s, think), "flashback is not from hand");
}

/// Sol Ring under Mm'menon taps for {C}{C} or {U}, never both.
#[test]
fn cost_mmmenon_sol_ring_yields_one_output_per_tap() {
    for (name, expected) in [("Metallic Mimic", true), ("Murmuring Volume", false)] {
        let mut s = cost_board(&["Mm'menon, the Right Hand", "Sol Ring", name]);
        mmmenon_helpers(&mut s, 0);
        on_board(&mut s, "Sol Ring");
        let top = pin_top(&mut s, &[name])[0];
        assert_eq!(castable(&mut s, top), expected, "{name}");
    }
}

/// Evendo's threshold ability funds an automatic payment: the Forest pays its
/// {G} and three creatures make three.
#[test]
fn station_evendo_funds_an_automatic_payment() {
    let mut s = cost_board(&[
        "Evendo, Waking Haven",
        "Forest",
        "Gray Ogre",
        "Murmuring Volume",
        "Hedron Archive",
    ]);
    let evendo = charged(&mut s, "Evendo, Waking Haven", 12);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    for _ in 0..3 {
        on_board(&mut s, "Gray Ogre");
    }
    let four = force_new_card_in_hand(&mut s, 0, "Hedron Archive");
    assert!(!castable(&mut s, four));
    let three = force_new_card_in_hand(&mut s, 0, "Murmuring Volume");
    assert!(castable(&mut s, three));
    cast_card(&mut s, three);
    settle(&mut s);
    assert!(tapped(&s, forest) && tapped(&s, evendo));
    assert_eq!(named(&s, 0, "Murmuring Volume"), 1);
}

/// Cast `name` from hand and pass until it has resolved or a decision waits.
fn tokens_cast(s: &mut Scenario, name: &str) {
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    tokens_resolve(s);
}

fn tokens_resolve(s: &mut Scenario) {
    for _ in 0..40 {
        if s.game().state.suspended_decision.is_some()
            || (s.game().state.stack_objects.is_empty()
                && s.action_space().kind == ActionSpaceKind::Priority)
        {
            return;
        }
        s.step_action(0);
    }
    panic!("did not resolve");
}

fn replacement_offered(s: &Scenario) -> bool {
    matches!(
        s.game().state.suspended_decision.as_ref(),
        Some(suspended) if matches!(
            suspended.decision,
            managym::flow::decision::Decision::OrderReplacement { .. }
        )
    )
}

fn accept_replacement(s: &mut Scenario) {
    choose(s, |action| {
        matches!(action, Action::ChooseMode { mode: 0, .. })
    });
}

fn decline_replacement(s: &mut Scenario) {
    choose(s, |action| matches!(action, Action::Decline { .. }));
}

/// Enchant `host` with a resolved Moonlit Meditation.
fn meditate(s: &mut Scenario, host: PermanentId) {
    s.set_player_mana_pool(0, "UUU");
    let aura = force_new_card_in_hand(s, 0, "Moonlit Meditation");
    cast_card(s, aura);
    assert!(s.choose_target(Target::Permanent(host)));
    settle(s);
}

/// CR 614.1a, 707.2: that many copies of the enchanted permanent, and only the
/// first time each turn.
#[test]
fn tokens_moonlit_copies_the_host_and_then_stops_asking() {
    let mut s = cohort(&["Moonlit Meditation", "Hill Giant", "Dragon Fodder"]);
    let host = on_board(&mut s, "Hill Giant");
    meditate(&mut s, host);

    tokens_cast(&mut s, "Dragon Fodder");
    assert!(replacement_offered(&s));
    accept_replacement(&mut s);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hill Giant"), 3);
    assert_eq!(named(&s, 0, "Goblin Token"), 0);

    tokens_cast(&mut s, "Dragon Fodder");
    assert!(!replacement_offered(&s));
    assert_eq!(named(&s, 0, "Goblin Token"), 2);
}

/// Declining creates the printed tokens, which spends the turn's first time.
#[test]
fn tokens_moonlit_declined_creation_closes_the_turn() {
    let mut s = cohort(&["Moonlit Meditation", "Hill Giant", "Dragon Fodder"]);
    let host = on_board(&mut s, "Hill Giant");
    meditate(&mut s, host);

    tokens_cast(&mut s, "Dragon Fodder");
    decline_replacement(&mut s);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Goblin Token"), 2);

    tokens_cast(&mut s, "Dragon Fodder");
    assert!(!replacement_offered(&s));
    assert_eq!(named(&s, 0, "Goblin Token"), 4);
    assert_eq!(named(&s, 0, "Hill Giant"), 1);
}

/// A token made before the Aura arrived already was the first time.
#[test]
fn tokens_moonlit_arriving_late_waits_for_the_next_turn() {
    let mut s = cohort(&["Moonlit Meditation", "Hill Giant", "Dragon Fodder"]);
    let host = on_board(&mut s, "Hill Giant");
    tokens_cast(&mut s, "Dragon Fodder");
    meditate(&mut s, host);

    tokens_cast(&mut s, "Dragon Fodder");
    assert!(!replacement_offered(&s));
    assert_eq!(named(&s, 0, "Goblin Token"), 4);
}

/// CR 616.1: with a doubler, either order makes four copies, and the optional
/// replacement is asked once.
#[test]
fn tokens_moonlit_and_doubling_season_make_four_copies_in_either_order() {
    for first in [0, 1] {
        let mut s = cohort(&[
            "Moonlit Meditation",
            "Hill Giant",
            "Dragon Fodder",
            "Doubling Season",
        ]);
        let host = on_board(&mut s, "Hill Giant");
        meditate(&mut s, host);
        on_board(&mut s, "Doubling Season");

        tokens_cast(&mut s, "Dragon Fodder");
        assert!(replacement_offered(&s));
        choose(
            &mut s,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == first),
        );
        if replacement_offered(&s) {
            // The doubler went first, so the copy is still offered.
            accept_replacement(&mut s);
        }
        assert!(!replacement_offered(&s));
        settle(&mut s);
        assert_eq!(named(&s, 0, "Hill Giant"), 5, "first={first}");
    }
}

/// CR 111.2: another player's tokens are not "you would create".
#[test]
fn tokens_moonlit_ignores_an_opponents_lander() {
    let mut s = cohort(&["Moonlit Meditation", "Hill Giant", "Edge Rover"]);
    let host = on_board(&mut s, "Hill Giant");
    meditate(&mut s, host);
    let rover = s.force_permanent_on_battlefield(1, "Edge Rover");
    let card = crate::support::inspect::card_of(&s, rover);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    // Player 0's own Lander is the one that is offered.
    assert!(replacement_offered(&s));
    accept_replacement(&mut s);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hill Giant"), 2);
    assert_eq!(named(&s, 1, "Lander Token"), 1);
    assert_eq!(named(&s, 0, "Lander Token"), 0);
}

/// Each player gets a Lander when Edge Rover dies.
#[test]
fn tokens_edge_rover_gives_every_player_a_lander() {
    let mut s = cohort(&["Edge Rover"]);
    let rover = on_board(&mut s, "Edge Rover");
    let card = crate::support::inspect::card_of(&s, rover);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert_eq!(named(&s, 0, "Lander Token"), 1);
    assert_eq!(named(&s, 1, "Lander Token"), 1);
}

/// Only a nontoken artifact makes Munitions, and Munitions deals its damage on
/// leaving by any route.
#[test]
fn tokens_weapons_manufacturing_munitions_fire_when_they_leave() {
    let mut s = cohort(&["Weapons Manufacturing", "Sol Ring"]);
    on_board(&mut s, "Weapons Manufacturing");
    tokens_cast(&mut s, "Sol Ring");
    settle(&mut s);
    assert_eq!(named(&s, 0, "Munitions"), 1);

    let munitions = crate::support::inspect::permanent_named(&s, "Munitions");
    let card = crate::support::inspect::card_of(&s, munitions);
    let life = s.game().state.players[1].life;
    move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, life - 2);
    assert_eq!(named(&s, 0, "Munitions"), 0);
}

/// Affinity counts Slivers; they gain double strike and haste; the upkeep
/// makes two.
#[test]
fn tokens_thrumming_hivepool_feeds_its_own_slivers() {
    let mut s = cost_board(&["Thrumming Hivepool"]);
    on_board(&mut s, "Thrumming Hivepool");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Sliver Token"), 2);
    let sliver = s.battlefield_permanents_named(0, "Sliver Token")[0];
    assert!(keywords(&s, sliver).has(Keyword::DoubleStrike));
    assert!(keywords(&s, sliver).has(Keyword::Haste));

    let second = force_new_card_in_hand(&mut s, 0, "Thrumming Hivepool");
    s.set_player_mana_pool(0, "CCCC");
    assert!(castable(&mut s, second), "{{6}} less two Slivers");
    s.set_player_mana_pool(0, "CCC");
    assert!(!castable(&mut s, second));
}

/// The Robot is created and equipped by the same ability.
#[test]
fn tokens_auxiliary_boosters_equips_its_robot() {
    let mut s = cohort(&["Auxiliary Boosters"]);
    tokens_cast(&mut s, "Auxiliary Boosters");
    settle(&mut s);
    let robot = s.battlefield_permanents_named(0, "Robot Token")[0];
    assert!(keywords(&s, robot).has(Keyword::Flying));
    let view = s.game().characteristics(robot);
    assert_eq!((view.power, view.toughness), (3, 4));
}

/// CR 702.82a: three lands make nine counters, and the entry trigger looks at
/// that many cards.
#[test]
fn entry_famished_worldsire_devours_lands_for_three_counters_each() {
    let mut s = cohort(&["Famished Worldsire", "Forest", "Sol Ring"]);
    let lands: Vec<_> = (0..3).map(|_| on_board(&mut s, "Forest")).collect();
    tokens_cast(&mut s, "Famished Worldsire");
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.stage, "as_enters_sacrifice");
    assert!(context.instruction.contains("to sacrifice"));
    let cards: Vec<_> = lands
        .iter()
        .map(|&land| crate::support::inspect::card_of(&s, land))
        .collect();
    // The button that ends the selection says what it keeps.
    let ending = |s: &Scenario| {
        let frame = s.game().semantic_decision_frame().unwrap();
        frame.offers.last().unwrap().label.clone()
    };
    assert_eq!(ending(&s), "Sacrifice nothing");
    for card in cards {
        select_card(&mut s, card);
        if s.game()
            .decision_context(PlayerId(0))
            .is_some_and(|c| c.stage == "as_enters_sacrifice")
        {
            assert_eq!(ending(&s), "Finish sacrificing");
        }
    }
    for _ in 0..40 {
        if matches!(
            s.game().state.suspended_decision.as_ref(),
            Some(suspended) if matches!(
                suspended.decision,
                managym::flow::decision::Decision::SelectObjects { .. }
            )
        ) {
            break;
        }
        s.step_action(0);
    }
    let giant = s.battlefield_permanents_named(0, "Famished Worldsire")[0];
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 9);
    assert_eq!(named(&s, 0, "Forest"), 0);
    let Some(suspended) = s.game().state.suspended_decision.as_ref() else {
        panic!("the entry trigger asks for lands");
    };
    let managym::flow::decision::Decision::SelectObjects { pool, .. } = &suspended.decision else {
        panic!("land selection");
    };
    assert_eq!(pool.len(), 9);
}

/// No lands given up: a 0/0 that dies, and its trigger looks at nothing.
#[test]
fn entry_famished_worldsire_without_lands_dies() {
    let mut s = cohort(&["Famished Worldsire"]);
    tokens_cast(&mut s, "Famished Worldsire");
    settle(&mut s);
    assert_eq!(named(&s, 0, "Famished Worldsire"), 0);
}

/// Lands that entered before the enchantment still count.
#[test]
fn entry_bioengineered_future_counts_this_turns_lands() {
    let mut s = cohort(&["Bioengineered Future", "Forest", "Gray Ogre"]);
    enter_and_settle(&mut s, "Forest");
    tokens_cast(&mut s, "Bioengineered Future");
    settle(&mut s);
    assert_eq!(named(&s, 0, "Lander Token"), 1);
    tokens_cast(&mut s, "Gray Ogre");
    settle(&mut s);
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
}

/// An artifact creature counts once and the Knight does not count itself.
#[test]
fn entry_luxknight_breacher_counts_each_other_permanent_once() {
    let mut s = cohort(&["Luxknight Breacher", "Edge Rover", "Gray Ogre", "Sol Ring"]);
    for name in ["Edge Rover", "Gray Ogre", "Sol Ring"] {
        on_board(&mut s, name);
    }
    tokens_cast(&mut s, "Luxknight Breacher");
    settle(&mut s);
    let knight = s.battlefield_permanents_named(0, "Luxknight Breacher")[0];
    assert_eq!(counters_of(&s, knight, CounterKind::PlusOnePlusOne), 3);
}

/// CR 614.12a, 702.82a: token copies of a devourer devour too, and
/// co-entering devourers never give up the same land.
#[test]
fn entry_co_entering_devourers_cannot_share_a_land() {
    let mut s = cohort(&[
        "Moonlit Meditation",
        "Famished Worldsire",
        "Dragon Fodder",
        "Forest",
    ]);
    let host = on_board(&mut s, "Famished Worldsire");
    until_end_of_turn(&mut s, host, Modification::pump(1, 1));
    meditate(&mut s, host);
    let lands: Vec<_> = (0..3).map(|_| on_board(&mut s, "Forest")).collect();
    let cards: Vec<_> = lands
        .iter()
        .map(|&land| crate::support::inspect::card_of(&s, land))
        .collect();

    tokens_cast(&mut s, "Dragon Fodder");
    accept_replacement(&mut s);
    if s.action_space().kind == ActionSpaceKind::Modal {
        // Which of the two entrants asks first.
        s.step_action(0);
    }
    select_card(&mut s, cards[0]);
    select_card(&mut s, cards[1]);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(offered_cards(&s), [cards[2]]);
}

/// A search fork taken at the optional offer resolves each branch on its own.
#[test]
fn tokens_moonlit_offer_survives_a_fork() {
    let mut s = cohort(&["Moonlit Meditation", "Hill Giant", "Dragon Fodder"]);
    let host = on_board(&mut s, "Hill Giant");
    meditate(&mut s, host);
    tokens_cast(&mut s, "Dragon Fodder");

    let mut declined =
        crate::support::play::fork_choosing(&s, |action| matches!(action, Action::Decline { .. }));
    accept_replacement(&mut s);
    settle(&mut s);
    settle(&mut declined);
    assert_eq!(named(&s, 0, "Hill Giant"), 3);
    assert_eq!(named(&declined, 0, "Goblin Token"), 2);
}

use crate::support::{
    game::{clear_hand, plant_in_graveyard},
    play::fork_choosing,
};
use managym::state::game_object::ObjectId;

/// A funded pool of exactly `mana` for `player`, then whether `card` is
/// castable.
fn affordable(s: &mut Scenario, player: usize, card: ObjectId, mana: &str) -> bool {
    s.set_player_mana_pool(player, mana);
    castable(s, card)
}

fn cost_target(s: &mut Scenario, id: PermanentId) {
    assert!(s.choose_target(Target::Permanent(id)), "legal target");
}

/// CR 601.2h, 702.185b: the chosen object stays where it is, and with neither
/// a creature nor a warped card the spell cannot be cast.
#[test]
fn cost_close_encounter_needs_a_creature_or_a_warped_card() {
    let mut s = cohort(&["Close Encounter", "Hill Giant", "Gray Ogre"]);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Close Encounter");
    assert!(!affordable(&mut s, 0, spell, "GG"));

    // A card another effect exiled was never warped.
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_card(&mut s, giant, ZoneType::Exile);
    assert!(!affordable(&mut s, 0, spell, "GG"));

    let mine = on_board(&mut s, "Hill Giant");
    s.set_player_mana_pool(0, "GG");
    cast_card(&mut s, spell);
    cost_target(&mut s, victim);
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
    assert!(s.game().state.permanent_of(card_of(&s, mine)).is_some());
}

/// A warped creature card in exile supplies its printed power.
#[test]
fn cost_close_encounter_reads_a_warped_card() {
    for leaves in [false, true] {
        let mut s = cohort(&["Close Encounter", "Starbreach Whale", "Hill Giant"]);
        let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
        let whale = force_new_card_in_hand(&mut s, 0, "Starbreach Whale");
        cast_printed_warp(&mut s, whale);
        let entered = resolve_cast(&mut s);
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        let exiled = s.game().state.zones.successor(entered).unwrap();
        assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));

        // Once with the card still there, once after it has left exile.
        let spell = force_new_card_in_hand(&mut s, 0, "Close Encounter");
        s.set_player_mana_pool(0, "GG");
        cast_card(&mut s, spell);
        cost_target(&mut s, victim);
        while s.action_space().kind != ActionSpaceKind::Priority {
            s.step_action(0);
        }
        if leaves {
            move_card(&mut s, exiled, ZoneType::Hand);
        }
        settle(&mut s);
        assert_eq!(named(&s, 1, "Hill Giant"), 0, "leaves={leaves}");
    }
}

/// CR 608.2h: the chosen creature's power is read as the spell resolves, from
/// last known information once it has left.
#[test]
fn cost_close_encounter_reads_current_then_last_known_power() {
    for leaves in [false, true] {
        let mut s = cohort(&["Close Encounter", "Gray Ogre", "Craw Wurm"]);
        let victim = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let mine = on_board(&mut s, "Gray Ogre");
        let spell = force_new_card_in_hand(&mut s, 0, "Close Encounter");
        s.set_player_mana_pool(0, "GG");
        cast_card(&mut s, spell);
        cost_target(&mut s, victim);
        // Finish announcing the cost before the creature changes.
        while s.action_space().kind != ActionSpaceKind::Priority {
            s.step_action(0);
        }
        until_end_of_turn(&mut s, mine, Modification::pump(2, 2));
        if leaves {
            let card = card_of(&s, mine);
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(named(&s, 1, "Craw Wurm"), 0, "leaves={leaves}");
    }
}

/// CR 601.2f, 614.1c: the exiled card costs {1} more and a land played this
/// way enters tapped.
#[test]
fn cast_lightstall_inquisitor_taxes_and_taps_what_it_exiles() {
    for (name, is_land) in [("Gray Ogre", false), ("Forest", true)] {
        let mut s = cohort(&["Lightstall Inquisitor", "Gray Ogre", "Forest"]);
        clear_hand(&mut s, 1);
        let held = force_new_card_in_hand(&mut s, 1, name);
        tokens_cast(&mut s, "Lightstall Inquisitor");
        settle(&mut s);
        let exiled = s.game().state.zones.successor(held).unwrap();
        assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile), "{name}");
        // Both terms are public, whichever kind of card was exiled.
        let id = s.game().state[exiled].id.0 as i32;
        for viewer in [PlayerId(0), PlayerId(1)] {
            let observation = Observation::for_player(s.game(), viewer);
            let row = observation
                .agent_cards
                .iter()
                .chain(&observation.opponent_cards)
                .find(|row| row.id == id)
                .unwrap();
            let grant = &row.cast_permissions[0];
            assert_eq!(grant.cost_increase, Some(ManaCost::parse("{1}")), "{name}");
            assert!(grant.lands_enter_tapped, "{name}");
        }
        // The card stays playable after the Inquisitor leaves.
        let angel = s.battlefield_permanents_named(0, "Lightstall Inquisitor")[0];
        let angel = card_of(&s, angel);
        move_card(&mut s, angel, ZoneType::Graveyard);
        // The permission waits for the normal timing.
        s.set_player_mana_pool(1, "RRRR");
        s.pass_priority();
        assert!(!has_action(&s, |a| matches!(
            a,
            Action::CastSpell { .. } | Action::PlayLand { .. }
        )));
        s.advance_to_active_step(1, StepKind::Main);
        if is_land {
            choose(
                &mut s,
                |a| matches!(a, Action::PlayLand { object, .. } if *object == exiled),
            );
            settle(&mut s);
            let land = s.battlefield_permanents_named(1, "Forest")[0];
            assert!(tapped(&s, land));
        } else {
            assert!(
                !affordable(&mut s, 1, exiled, "RRR"),
                "{{2}}{{R}} plus {{1}}"
            );
            assert!(affordable(&mut s, 1, exiled, "RRRR"));
        }
    }
}

/// CR 118.9: each player's first spell of their own turn may be free.
#[test]
fn cast_weftwalking_frees_each_players_first_spell_on_their_turn() {
    let mut s = cohort(&["Weftwalking", "Gray Ogre", "Lightning Bolt"]);
    on_board(&mut s, "Weftwalking");
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    let theirs = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let second = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "");
    assert!(castable(&mut s, first));
    cast_card(&mut s, first);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Gray Ogre"), 1);
    assert!(!affordable(&mut s, 0, second, ""));
    // Not free on someone else's turn.
    s.pass_priority();
    assert!(!affordable(&mut s, 1, theirs, ""));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(affordable(&mut s, 1, theirs, ""));
}

/// The entry trigger needs a cast, and draws seven after shuffling both zones.
#[test]
fn cast_weftwalking_refills_only_when_cast() {
    let mut s = cohort(&["Weftwalking", "Gray Ogre"]);
    clear_hand(&mut s, 0);
    let buried = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    tokens_cast(&mut s, "Weftwalking");
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 7);
    assert_ne!(zone_of(&s, buried), Some(ZoneType::Graveyard));

    let mut s = cohort(&["Weftwalking"]);
    clear_hand(&mut s, 0);
    enter_and_settle(&mut s, "Weftwalking");
    assert_eq!(hand(&s, 0).len(), 0);
}

/// CR 702.21a, 701.9b: the opponent pays by discarding a card nobody chooses,
/// or the spell is countered.
#[test]
fn cost_alpharael_ward_discards_at_random() {
    for cards in [0, 2] {
        let mut s = cohort(&["Alpharael, Stonechosen", "Lightning Bolt", "Gray Ogre"]);
        let ward = on_board(&mut s, "Alpharael, Stonechosen");
        s.pass_priority();
        clear_hand(&mut s, 1);
        let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
        for _ in 0..cards {
            force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        }
        s.set_player_mana_pool(1, "R");
        cast_card(&mut s, bolt);
        cost_target(&mut s, ward);
        for _ in 0..10 {
            if s.game().state.suspended_decision.is_some() {
                break;
            }
            s.pass_priority();
        }
        if cards > 0 {
            let mut fork = fork_choosing(&s, |a| matches!(a, Action::PayCost { .. }));
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            // A fork discards the same card.
            assert_eq!(hand(&fork, 1), hand(&s, 1));
            settle(&mut fork);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 1).len(), usize::from(cards > 0));
        // The Bolt resolves only when ward was paid.
        assert_eq!(
            named(&s, 0, "Alpharael, Stonechosen"),
            usize::from(cards == 0),
            "cards={cards}"
        );
    }
}

/// Void: the defending player loses half their life, rounded up.
#[test]
fn cost_alpharael_halves_life_after_void() {
    // Eleven of 21 are lost to the trigger before 3 combat damage.
    for (void, start, end) in [(false, 20, 17), (true, 21, 7)] {
        let mut s = cohort(&["Alpharael, Stonechosen", "Sol Ring"]);
        let attacker = on_board(&mut s, "Alpharael, Stonechosen");
        clear_summoning_sickness(&mut s, attacker);
        s.game_mut().state.players[1].life = start;
        if void {
            let ring = on_board(&mut s, "Sol Ring");
            let ring = card_of(&s, ring);
            move_card(&mut s, ring, ZoneType::Graveyard);
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        s.advance_to_step(StepKind::DeclareAttackers);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, attacker);
        s.advance_to_step(StepKind::EndOfCombat);
        assert_eq!(s.game().state.players[1].life, end, "void={void}");
    }
}

/// The second spell of the turn costs {2} less; the third pays full.
#[test]
fn cost_uthros_psionicist_discounts_only_the_second_spell() {
    let mut s = cohort(&["Uthros Psionicist", "Gray Ogre"]);
    on_board(&mut s, "Uthros Psionicist");
    let cards: Vec<_> = (0..3)
        .map(|_| force_new_card_in_hand(&mut s, 0, "Gray Ogre"))
        .collect();
    assert!(!affordable(&mut s, 0, cards[0], "R"));
    for (index, mana) in ["RRR", "R", "RRR"].into_iter().enumerate() {
        if index == 2 {
            assert!(!affordable(&mut s, 0, cards[2], "RR"));
        }
        assert!(affordable(&mut s, 0, cards[index], mana), "{index}");
        cast_card(&mut s, cards[index]);
        settle(&mut s);
    }
}

#[test]
fn cost_gigastorm_titan_and_mental_modulation_read_the_turn() {
    let mut s = cohort(&["Gigastorm Titan", "Mental Modulation", "Gray Ogre"]);
    let titan = force_new_card_in_hand(&mut s, 0, "Gigastorm Titan");
    assert!(!affordable(&mut s, 0, titan, "UU"));
    let ogre = on_board(&mut s, "Gray Ogre");
    let tap = force_new_card_in_hand(&mut s, 0, "Mental Modulation");
    assert!(affordable(&mut s, 0, tap, "U"), "your turn");
    cast_card(&mut s, tap);
    cost_target(&mut s, ogre);
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert!(affordable(&mut s, 0, titan, "UU"));
}

#[test]
fn cost_lashwhip_predator_counts_three_opposing_creatures() {
    let mut s = cohort(&["Lashwhip Predator", "Gray Ogre"]);
    let predator = force_new_card_in_hand(&mut s, 0, "Lashwhip Predator");
    for count in 1..=3 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        assert_eq!(
            affordable(&mut s, 0, predator, "GGGG"),
            count == 3,
            "{count}"
        );
    }
}

/// The price follows the target: only a blocking creature earns the {1}.
#[test]
fn cost_dark_endurance_is_cheaper_on_a_blocker() {
    let mut s = cohort(&["Dark Endurance", "Gray Ogre", "Hill Giant"]);
    let attacker = on_board(&mut s, "Hill Giant");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let spell = force_new_card_in_hand(&mut s, 0, "Dark Endurance");
    assert!(!affordable(&mut s, 0, spell, "B"));
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, attacker);
    for _ in 0..10 {
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.turn.current_step_kind() == StepKind::DeclareBlockers
        {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            s.declare_block();
        } else {
            s.pass_priority();
        }
    }
    assert!(affordable(&mut s, 0, spell, "B"));
    cast_card(&mut s, spell);
    cost_target(&mut s, blocker);
    settle(&mut s);
    assert!(keywords(&s, blocker).has(Keyword::Indestructible));
}

/// Each Sami grants affinity for artifacts, which reduces generic mana only.
#[test]
fn cost_sami_gives_spells_affinity_for_artifacts() {
    let mut s = cohort(&["Sami, Wildcat Captain", "Sol Ring", "Gray Ogre"]);
    on_board(&mut s, "Sami, Wildcat Captain");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(!affordable(&mut s, 0, ogre, "RR"));
    on_board(&mut s, "Sol Ring");
    assert!(affordable(&mut s, 0, ogre, "RR"));
    on_board(&mut s, "Sol Ring");
    on_board(&mut s, "Sol Ring");
    assert!(affordable(&mut s, 0, ogre, "R"));
    assert!(
        !affordable(&mut s, 0, ogre, ""),
        "colored mana is still owed"
    );
}

#[test]
fn cost_thaumaton_torpedo_is_cheaper_after_a_spacecraft_attack() {
    let mut s = cohort(&["Thaumaton Torpedo", "Gray Ogre"]);
    on_board(&mut s, "Thaumaton Torpedo");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "CCCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ActivateAbility { .. }
    )));
    s.set_player_mana_pool(0, "CCCCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(has_action(&s, |a| matches!(
        a,
        Action::ActivateAbility { .. }
    )));
}

#[test]
fn cost_starport_security_is_cheaper_beside_a_countered_creature() {
    let mut s = cohort(&["Starport Security", "Gray Ogre"]);
    let guard = on_board(&mut s, "Starport Security");
    clear_summoning_sickness(&mut s, guard);
    let ogre = on_board(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "WW");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ActivateAbility { .. }
    )));
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        cost_target(&mut s, ogre);
    }
    settle(&mut s);
    assert!(tapped(&s, ogre) && tapped(&s, guard));
}

#[test]
fn cost_embrace_oblivion_sacrifices_before_destroying() {
    let mut s = cohort(&["Embrace Oblivion", "Sol Ring", "Gray Ogre"]);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Embrace Oblivion");
    assert!(!affordable(&mut s, 0, spell, "B"), "nothing to sacrifice");
    on_board(&mut s, "Sol Ring");
    s.set_player_mana_pool(0, "B");
    cast_card(&mut s, spell);
    cost_target(&mut s, victim);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Sol Ring"), 0);
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
}

/// The counter may come from any creature you control.
#[test]
fn cost_sunstar_chaplain_spends_a_counter_to_tap() {
    let mut s = cohort(&["Sunstar Chaplain", "Gray Ogre"]);
    on_board(&mut s, "Sunstar Chaplain");
    let ogre = on_board(&mut s, "Gray Ogre");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "WW");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    cost_target(&mut s, victim);
    settle(&mut s);
    assert!(tapped(&s, victim));
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn cost_rust_harvester_grows_then_deals_its_power() {
    let mut s = cohort(&["Rust Harvester", "Sol Ring"]);
    let robot = on_board(&mut s, "Rust Harvester");
    clear_summoning_sickness(&mut s, robot);
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ActivateAbility { .. }
    )));
    plant_in_graveyard(&mut s, 0, "Sol Ring");
    s.game_mut().scenario_refresh_priority().unwrap();
    let life = s.game().state.players[1].life;
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(counters_of(&s, robot, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.game().state.players[1].life, life - 2);
}

/// Void: the copy is cast without paying, and the card stays in exile.
#[test]
fn cast_roving_actuator_casts_a_copy_after_void() {
    let mut s = cohort(&["Roving Actuator", "Lightning Bolt", "Sol Ring"]);
    let ring = on_board(&mut s, "Sol Ring");
    let ring = card_of(&s, ring);
    move_card(&mut s, ring, ZoneType::Graveyard);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let life = s.game().state.players[1].life;
    enter_until_target(&mut s, "Roving Actuator");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    for _ in 0..40 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Player(PlayerId(1))));
                break;
            }
            _ if has_action(&s, |a| matches!(a, Action::CastSpell { .. })) => {
                choose(&mut s, |a| matches!(a, Action::CastSpell { .. }));
            }
            _ => s.step_action(0),
        }
    }
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, life - 3);
    let exiled = s.game().state.zones.successor(bolt).unwrap();
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
}

#[test]
fn cast_icetill_explorer_replays_lands_and_mills() {
    let mut s = cohort(&["Icetill Explorer", "Forest"]);
    on_board(&mut s, "Icetill Explorer");
    clear_hand(&mut s, 0);
    let buried = plant_in_graveyard(&mut s, 0, "Forest");
    let held = force_new_card_in_hand(&mut s, 0, "Forest");
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .len();
    for object in [held, buried] {
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object: land, .. } if *land == object),
        );
        settle(&mut s);
    }
    assert_eq!(named(&s, 0, "Forest"), 2);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .len(),
        library - 2
    );
}

fn result_cast(s: &mut Scenario, name: &str, mana: &str) {
    s.set_player_mana_pool(0, mana);
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
}

fn result_pt(s: &Scenario, id: PermanentId) -> (i32, i32) {
    let ch = s.game().characteristics(id);
    (ch.power, ch.toughness)
}

fn life(s: &Scenario, player: usize) -> i32 {
    s.game().state.players[player].life
}

fn set_life(s: &mut Scenario, player: usize, value: i32) {
    s.game_mut().state.players[player].life = value;
}

fn library_size(s: &Scenario, player: usize) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(player))
        .len()
}

fn hand_size(s: &Scenario, player: usize) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(player))
        .len()
}

/// CR 119.5: the difference is gained or lost, rounded up from half of 20.
#[test]
fn result_the_endstone_sets_life_to_half() {
    for (before, after) in [(17, 10), (4, 10), (10, 10)] {
        let mut s = cohort(&["The Endstone", "Forest"]);
        on_board(&mut s, "The Endstone");
        set_life(&mut s, 0, before);
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(life(&s, 0), after, "{before}");
    }
}

#[test]
fn result_the_endstone_draws_for_a_land_played() {
    let mut s = cohort(&["The Endstone", "Forest"]);
    on_board(&mut s, "The Endstone");
    clear_hand(&mut s, 0);
    force_new_card_in_hand(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(&mut s, |a| matches!(a, Action::PlayLand { .. }));
    settle(&mut s);
    assert_eq!(hand_size(&s, 0), 1);
}

#[test]
fn result_zero_point_ballad_bounds_toughness_and_returns_at_six() {
    for x in [3, 6] {
        let mut s = cohort(&["Zero Point Ballad", "Gray Ogre", "Craw Wurm"]);
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Craw Wurm");
        result_cast(&mut s, "Zero Point Ballad", "BBBBBBB");
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == x),
        );
        settle(&mut s);
        assert_eq!(life(&s, 0), 20 - x as i32, "{x}");
        assert_eq!(named(&s, 1, "Gray Ogre"), 0, "{x}");
        // Craw Wurm's toughness is 4.
        assert_eq!(named(&s, 1, "Craw Wurm"), usize::from(x < 4), "{x}");
        if x >= 6 {
            assert_eq!(
                named(&s, 0, "Gray Ogre") + named(&s, 0, "Craw Wurm"),
                1,
                "one comes back under the caster"
            );
        }
    }
}

/// "If they do" gives the Lander to Divert Disaster's controller.
#[test]
fn result_divert_disaster_pays_out_a_lander_only_when_paid() {
    for pays in [true, false] {
        let mut s = cohort(&["Divert Disaster", "Gray Ogre"]);
        s.set_player_mana_pool(0, "RRRRR");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        cast_card(&mut s, ogre);
        let spell = top_spell(&s).object;
        // The opponent holds the Disaster.
        choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
        s.set_player_mana_pool(1, "UU");
        let disaster = force_new_card_in_hand(&mut s, 1, "Divert Disaster");
        s.set_player_mana_pool(0, "RR");
        cast_card(&mut s, disaster);
        assert!(s.choose_target(Target::StackSpell(spell)));
        for _ in 0..20 {
            if has_action(&s, |a| matches!(a, Action::Decline { .. })) {
                break;
            }
            s.step_action(0);
        }
        if pays {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(named(&s, 0, "Gray Ogre"), usize::from(pays));
        assert_eq!(named(&s, 1, "Lander Token"), usize::from(pays));
    }
}

/// CR 603.7: not this turn's end step, only the one on your next turn.
#[test]
fn result_kav_landseeker_sacrifices_its_lander_on_your_next_turn() {
    let mut s = cohort(&["Kav Landseeker", "Forest"]);
    enter_and_settle(&mut s, "Kav Landseeker");
    assert_eq!(named(&s, 0, "Lander Token"), 1);
    // The wait says "next turn", not this turn's end step.
    assert!(Observation::for_player(s.game(), PlayerId(1))
        .continuation
        .iter()
        .any(|frame| frame.kind == 10 && frame.decision == 10));
    let forests = named(&s, 0, "Forest");
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Lander Token"), 1);
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Lander Token"), 1);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Lander Token"), 0);
    // Not sacrificed through its own ability: no search.
    assert_eq!(named(&s, 0, "Forest"), forests);
}

/// CR 603.7b, 725.1: a next turn that ends before its end step takes the
/// wait with it; the Lander stays at later end steps (XMage
/// `KavLandseekerTest.test_TimeStop`).
#[test]
fn result_kav_landseeker_keeps_its_lander_when_that_end_step_is_skipped() {
    let mut s = cohort(&["Kav Landseeker", "Gray Ogre"]);
    enter_and_settle(&mut s, "Kav Landseeker");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    // Stand-in for Time Stop: an entering creature that ends the turn.
    use crate::support::game::inject_ability;
    use managym::state::{
        ability::{Ability, Effect, TriggerSubject},
        predicate::CardPredicate,
    };
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    inject_ability(
        &mut s,
        ogre,
        Ability::when_enters(
            TriggerSubject::any(CardPredicate::creature()),
            vec![Effect::EndTheTurn],
        ),
    );
    move_and_settle(&mut s, ogre, ZoneType::Battlefield);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().state.delayed_triggers.is_empty());
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Lander Token"), 1);
}

/// CR 615.12: a shield counter comes off but combat damage is still dealt.
#[test]
fn result_frenzied_baloth_stops_combat_prevention_only() {
    let mut s = cohort(&["Frenzied Baloth", "Gray Ogre", "Lightning Bolt"]);
    let baloth = on_board(&mut s, "Frenzied Baloth");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bystander = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, blocker, CounterKind::Shield, 1);
    set_counters(&mut s, bystander, CounterKind::Shield, 1);
    result_cast(&mut s, "Lightning Bolt", "R");
    cost_target(&mut s, bystander);
    settle(&mut s);
    assert_eq!(
        named(&s, 1, "Gray Ogre"),
        2,
        "noncombat damage is prevented"
    );
    clear_summoning_sickness(&mut s, baloth);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, baloth);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    });
    s.advance_to_step(StepKind::Main);
    assert_eq!(named(&s, 1, "Gray Ogre"), 1);
}

#[test]
fn result_sothera_exiles_for_each_death_and_returns_one() {
    let mut s = cohort(&[
        "Sothera, the Supervoid",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    on_board(&mut s, "Sothera, the Supervoid");
    let mine = on_board(&mut s, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    result_cast(&mut s, "Lightning Bolt", "R");
    cost_target(&mut s, mine);
    settle(&mut s);
    assert_eq!(named(&s, 1, "Hill Giant"), 0);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Sothera, the Supervoid"), 0);
    let returned = s.battlefield_permanents_named(0, "Hill Giant");
    assert_eq!(returned.len(), 1);
    assert_eq!(counters_of(&s, returned[0], CounterKind::PlusOnePlusOne), 2);
}

#[test]
fn result_requiem_monolith_turns_damage_into_cards() {
    let mut s = cohort(&["Requiem Monolith", "Hill Giant"]);
    let monolith = on_board(&mut s, "Requiem Monolith");
    let giant = on_board(&mut s, "Hill Giant");
    let held = hand_size(&s, 0);
    activate(&mut s, monolith, 0);
    cost_target(&mut s, giant);
    for _ in 0..20 {
        if has_action(&s, |a| matches!(a, Action::PayCost { .. })) {
            break;
        }
        s.step_action(0);
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(hand_size(&s, 0), held + 1);
    assert_eq!(life(&s, 0), 19);
}

#[test]
fn result_terrapact_intimidator_lets_the_opponent_choose() {
    for accepts in [true, false] {
        let mut s = cohort(&["Terrapact Intimidator", "Forest"]);
        result_cast(&mut s, "Terrapact Intimidator", "RR");
        for _ in 0..20 {
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::Player(PlayerId(1))));
            } else if has_action(&s, |a| matches!(a, Action::Decline { .. })) {
                break;
            } else {
                s.step_action(0);
            }
        }
        if accepts {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let kavu = s.battlefield_permanents_named(0, "Terrapact Intimidator")[0];
        assert_eq!(named(&s, 0, "Lander Token"), if accepts { 2 } else { 0 });
        assert_eq!(
            counters_of(&s, kavu, CounterKind::PlusOnePlusOne),
            if accepts { 0 } else { 2 }
        );
    }
}

#[test]
fn result_cosmogoyf_counts_its_owners_exiled_cards() {
    let mut s = cohort(&["Cosmogoyf", "Gray Ogre"]);
    let goyf = on_board(&mut s, "Cosmogoyf");
    assert_eq!(result_pt(&s, goyf), (0, 1));
    for player in [0, 0, 1] {
        let card = force_new_card_in_hand(&mut s, player, "Gray Ogre");
        move_card(&mut s, card, ZoneType::Exile);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(result_pt(&s, goyf), (2, 3));
}

#[test]
fn result_mutinous_massacre_destroys_a_parity_and_borrows_the_rest() {
    let mut s = cohort(&["Mutinous Massacre", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre"); // mana value 3
    s.force_permanent_on_battlefield(1, "Hill Giant"); // mana value 4
    result_cast(&mut s, "Mutinous Massacre", "BBBRRRR");
    for _ in 0..20 {
        if has_action(&s, |a| matches!(a, Action::ChooseMode { .. })) {
            break;
        }
        s.step_action(0);
    }
    // Odd.
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    settle(&mut s);
    let survivors = (named(&s, 0, "Gray Ogre"), named(&s, 0, "Hill Giant"));
    assert_eq!(named(&s, 1, "Gray Ogre") + named(&s, 1, "Hill Giant"), 0);
    assert_eq!(survivors.0 + survivors.1, 1);
}

#[test]
fn result_scout_for_survivors_returns_with_counters_under_the_total() {
    let mut s = cohort(&["Scout for Survivors", "Savannah Lions", "Hill Giant"]);
    let lion = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    result_cast(&mut s, "Scout for Survivors", "WWW");
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ChooseTarget { target: Target::GraveyardCard(card), .. } if *card == giant)
    ));
    assert!(s.choose_target(Target::GraveyardCard(lion)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    let lion = s.battlefield_permanents_named(0, "Savannah Lions")[0];
    assert_eq!(counters_of(&s, lion, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn result_tezzeret_gains_loyalty_and_grows_artifact_creatures() {
    let mut s = cohort(&["Tezzeret, Cruel Captain", "Sol Ring"]);
    let tezzeret = enter_and_settle(&mut s, "Tezzeret, Cruel Captain");
    let tezzeret = s.game().state.permanent_of(tezzeret).unwrap();
    assert_eq!(counters_of(&s, tezzeret, CounterKind::Loyalty), 4);
    enter_and_settle(&mut s, "Sol Ring");
    assert_eq!(counters_of(&s, tezzeret, CounterKind::Loyalty), 5);
}

/// "Wasn't dealt damage" is read before the destruction.
#[test]
fn result_fallers_faithful_draws_for_an_unharmed_creature() {
    let mut s = cohort(&["Faller's Faithful", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let held = hand_size(&s, 1);
    let ogre = s.battlefield_permanents_named(1, "Gray Ogre")[0];
    result_cast(&mut s, "Faller's Faithful", "BBB");
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            break;
        }
        s.step_action(0);
    }
    cost_target(&mut s, ogre);
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
    assert_eq!(hand_size(&s, 1), held + 2);
}

#[test]
fn result_singularity_rupture_wraths_and_mills_the_targets() {
    for targets in [0, 1] {
        let mut s = cohort(&["Singularity Rupture", "Gray Ogre"]);
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        let before = library_size(&s, 1);
        result_cast(&mut s, "Singularity Rupture", "UBBBBB");
        if targets == 1 {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        }
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(named(&s, 1, "Gray Ogre"), 0, "{targets}");
        assert_eq!(
            library_size(&s, 1),
            before - targets * (before / 2),
            "{targets}"
        );
    }
}

#[test]
fn result_chorale_of_the_void_steals_an_attacker_then_leaves() {
    let mut s = cohort(&["Chorale of the Void", "Gray Ogre", "Hill Giant"]);
    let host = on_board(&mut s, "Gray Ogre");
    clear_summoning_sickness(&mut s, host);
    let theirs = plant_in_graveyard(&mut s, 1, "Hill Giant");
    result_cast(&mut s, "Chorale of the Void", "BBBB");
    cost_target(&mut s, host);
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, host);
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::GraveyardCard(theirs)));
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hill Giant"), 1);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Chorale of the Void"), 0);
}

/// Both tokens of a doubled creation are "that token" (CR 614.1a, 603.7c).
#[test]
fn result_kav_landseeker_sacrifices_every_token_it_made() {
    let mut s = cohort(&["Kav Landseeker", "Exalted Sunborn"]);
    on_board(&mut s, "Exalted Sunborn");
    enter_and_settle(&mut s, "Kav Landseeker");
    assert_eq!(named(&s, 0, "Lander Token"), 2);
    // Entered on the opponent's turn: the next turn of yours is the one.
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Lander Token"), 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Lander Token"), 0);
}

#[test]
fn result_kav_landseeker_sacrifices_a_moonlit_copy() {
    let mut s = cohort(&["Kav Landseeker", "Moonlit Meditation", "Hill Giant"]);
    let host = on_board(&mut s, "Hill Giant");
    meditate(&mut s, host);
    tokens_cast(&mut s, "Kav Landseeker");
    accept_replacement(&mut s);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hill Giant"), 2);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hill Giant"), 1);
}

#[test]
fn result_fallers_faithful_draws_nothing_for_a_wounded_creature() {
    let mut s = cohort(&["Faller's Faithful", "Hill Giant", "Shock"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    result_cast(&mut s, "Shock", "R");
    cost_target(&mut s, giant);
    settle(&mut s);
    let held = hand_size(&s, 1);
    result_cast(&mut s, "Faller's Faithful", "BBB");
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            break;
        }
        s.step_action(0);
    }
    cost_target(&mut s, giant);
    settle(&mut s);
    assert_eq!(named(&s, 1, "Hill Giant"), 0);
    assert_eq!(hand_size(&s, 1), held);
}

/// X = 0 destroys only toughness 0 or less, and loses no life.
#[test]
fn result_zero_point_ballad_at_zero_spares_every_living_creature() {
    let mut s = cohort(&["Zero Point Ballad", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    result_cast(&mut s, "Zero Point Ballad", "B");
    if has_action(&s, |a| matches!(a, Action::ChooseMode { .. })) {
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    }
    settle(&mut s);
    assert_eq!((named(&s, 1, "Gray Ogre"), life(&s, 0)), (1, 20));
}

/// The emblem animates a noncreature artifact as a 0/0 Robot with its
/// counters, and leaves a creature's own size alone.
#[test]
fn result_tezzeret_emblem_animates_a_noncreature_artifact() {
    let mut s = cohort(&["Tezzeret, Cruel Captain", "Sol Ring"]);
    let tezzeret = enter_and_settle(&mut s, "Tezzeret, Cruel Captain");
    let tezzeret = s.game().state.permanent_of(tezzeret).unwrap();
    set_counters(&mut s, tezzeret, CounterKind::Loyalty, 7);
    let ring = on_board(&mut s, "Sol Ring");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, tezzeret, 2);
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    cost_target(&mut s, ring);
    settle(&mut s);
    assert_eq!(result_pt(&s, ring), (3, 3));
}

/// Select the first offered card.
fn artifact_select(s: &mut Scenario) {
    let offered = offered_cards(s)[0];
    select_card(s, offered);
}

fn artifact_enter(s: &mut Scenario, name: &str) {
    let card = force_new_card_in_hand(s, 0, name);
    move_card(s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
}

fn artifact_mana(s: &mut Scenario) {
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
}

/// Pass until a target is asked for.
fn artifact_until_target(s: &mut Scenario) {
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            return;
        }
        s.step_action(0);
    }
    panic!("no target requested");
}

fn artifact_pay(s: &mut Scenario) {
    for _ in 0..40 {
        if has_action(s, |a| matches!(a, Action::PayCost { .. })) {
            choose(s, |a| matches!(a, Action::PayCost { .. }));
            return;
        }
        s.step_action(0);
    }
    panic!("no payment offered");
}

fn artifact_decline(s: &mut Scenario) {
    for _ in 0..40 {
        if has_action(s, |a| matches!(a, Action::Decline { .. })) {
            choose(s, |a| matches!(a, Action::Decline { .. }));
            return;
        }
        s.step_action(0);
    }
    panic!("nothing to decline");
}

#[test]
fn artifact_ragost_makes_artifacts_foods_and_untaps_after_life_gain() {
    let mut s = cohort(&["Ragost, Deft Gastronaut", "Sol Ring"]);
    let ragost = on_board(&mut s, "Ragost, Deft Gastronaut");
    clear_summoning_sickness(&mut s, ragost);
    assert!(!offers_ability(&mut s, ragost, 0), "no Food to sacrifice");
    let ring = on_board(&mut s, "Sol Ring");
    artifact_mana(&mut s);
    // The granted Food ability is the Ring's second, after its mana ability.
    // It keeps its mana ability beside the Food one.
    assert!(offers_ability(&mut s, ring, 0) || offers_ability(&mut s, ring, 1));
    activate(&mut s, ragost, 0);
    settle(&mut s);
    assert_eq!((life(&s, 1), named(&s, 0, "Sol Ring")), (17, 0));
    assert!(tapped(&s, ragost));
    // No life gained: Ragost stays tapped through this end step.
    s.advance_to_step(StepKind::End);
    assert!(s.game().state.stack_objects.is_empty(), "no trigger at all");
    settle(&mut s);
    assert!(tapped(&s, ragost));
    // A Food eaten on the opponent's turn untaps Ragost at that end step.
    let ring = on_board(&mut s, "Sol Ring");
    s.advance_to_active_step(1, StepKind::Main);
    s.game_mut().state.permanents[ragost]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().state.players[0].life = 10;
    s.pass_priority();
    artifact_mana(&mut s);
    let index = (0..2).find(|i| offers_ability(&mut s, ring, *i)).unwrap();
    activate(&mut s, ring, index);
    settle(&mut s);
    assert_eq!(life(&s, 0), 13);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert!(!tapped(&s, ragost));
}

#[test]
fn artifact_memorial_vault_exiles_one_more_than_the_mana_value() {
    let mut s = cohort(&["Memorial Vault", "Hedron Archive", "Forest"]);
    let vault = on_board(&mut s, "Memorial Vault");
    assert!(!offers_ability(&mut s, vault, 0), "needs another artifact");
    on_board(&mut s, "Hedron Archive");
    let before = library_size(&s, 0);
    activate(&mut s, vault, 0);
    settle(&mut s);
    assert_eq!(library_size(&s, 0), before - 5);
    assert_eq!(named(&s, 0, "Hedron Archive"), 0);
}

#[test]
fn artifact_pulsar_squadron_ace_takes_a_spacecraft_or_grows() {
    for (top, takes) in [("Wurmwall Sweeper", true), ("Gray Ogre", false)] {
        let mut s = cohort(&["Pulsar Squadron Ace", "Wurmwall Sweeper", "Gray Ogre"]);
        pin_top(&mut s, &[top]);
        if !takes {
            // No Spacecraft among the five.
            pin_top(
                &mut s,
                &["Gray Ogre", "Gray Ogre", "Gray Ogre", "Gray Ogre"],
            );
        }
        let held = hand_size(&s, 0);
        // Stop at the look: `settle` would decline it.
        artifact_enter(&mut s, "Pulsar Squadron Ace");
        for step in 0..20 {
            if !offered_cards(&s).is_empty()
                || (step > 0 && s.game().state.stack_objects.is_empty())
            {
                break;
            }
            s.step_action(0);
        }
        if takes {
            artifact_select(&mut s);
        }
        settle(&mut s);
        let ace = s.battlefield_permanents_named(0, "Pulsar Squadron Ace")[0];
        assert_eq!(
            counters_of(&s, ace, CounterKind::PlusOnePlusOne),
            i32::from(!takes),
            "{top}"
        );
        assert_eq!(hand_size(&s, 0), held + usize::from(takes), "{top}");
    }
}

#[test]
fn artifact_invasive_maneuvers_hits_harder_with_a_spacecraft() {
    for (spacecraft, dies) in [(false, false), (true, true)] {
        let mut s = cohort(&["Invasive Maneuvers", "Wurmwall Sweeper", "Hill Giant"]);
        // Four toughness: three damage is short, five is not.
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
        if spacecraft {
            on_board(&mut s, "Wurmwall Sweeper");
        }
        result_cast(&mut s, "Invasive Maneuvers", "RR");
        cost_target(&mut s, giant);
        settle(&mut s);
        assert_eq!(named(&s, 1, "Hill Giant"), usize::from(!dies));
    }
}

/// A Spacecraft that is also a creature counts once.
#[test]
fn artifact_focus_fire_counts_each_creature_or_spacecraft_once() {
    let mut s = cohort(&["Focus Fire", "Wurmwall Sweeper", "Hill Giant"]);
    let sweeper = on_board(&mut s, "Wurmwall Sweeper");
    set_counters(&mut s, sweeper, CounterKind::Charge, 4);
    let attacker = on_board(&mut s, "Hill Giant");
    // Five toughness tells four damage from a double count's five.
    set_counters(&mut s, attacker, CounterKind::PlusOnePlusOne, 2);
    attack(&mut s, attacker);
    artifact_mana(&mut s);
    let card = force_new_card_in_hand(&mut s, 0, "Focus Fire");
    cast_card(&mut s, card);
    cost_target(&mut s, attacker);
    settle(&mut s);
    // 2 + the Giant + the Sweeper.
    assert_eq!(
        s.game().state.permanents[attacker].as_ref().unwrap().damage,
        4
    );
}

#[test]
fn artifact_seedship_broodtender_returns_a_spacecraft() {
    let mut s = cohort(&["Seedship Broodtender", "Wurmwall Sweeper"]);
    let ship = plant_in_graveyard(&mut s, 0, "Wurmwall Sweeper");
    let before = library_size(&s, 0);
    let tender = enter_and_settle(&mut s, "Seedship Broodtender");
    assert_eq!(library_size(&s, 0), before - 4);
    let tender = s.game().state.permanent_of(tender).unwrap();
    artifact_mana(&mut s);
    activate(&mut s, tender, 0);
    assert!(s.choose_target(Target::GraveyardCard(ship)));
    settle(&mut s);
    assert_eq!(named(&s, 0, "Wurmwall Sweeper"), 1);
    assert_eq!(named(&s, 0, "Seedship Broodtender"), 0);
}

#[test]
fn artifact_emissary_escort_reads_the_greatest_other_mana_value() {
    let mut s = cohort(&["Emissary Escort", "Sol Ring", "Hedron Archive"]);
    let escort = on_board(&mut s, "Emissary Escort");
    assert_eq!(result_pt(&s, escort), (0, 4), "itself does not count");
    on_board(&mut s, "Sol Ring");
    on_board(&mut s, "Hedron Archive");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(result_pt(&s, escort), (4, 4));
}

#[test]
fn artifact_mechan_assembler_builds_once_each_turn() {
    let mut s = cohort(&["Mechan Assembler", "Sol Ring"]);
    on_board(&mut s, "Mechan Assembler");
    enter_and_settle(&mut s, "Sol Ring");
    enter_and_settle(&mut s, "Sol Ring");
    assert_eq!(named(&s, 0, "Robot Token"), 1);
}

#[test]
fn artifact_mechan_shieldmate_attacks_once_an_artifact_entered() {
    for entered in [false, true] {
        let mut s = cohort(&["Mechan Shieldmate", "Sol Ring"]);
        let mate = on_board(&mut s, "Mechan Shieldmate");
        clear_summoning_sickness(&mut s, mate);
        if entered {
            // It entered and left: it still counts.
            let ring = enter_and_settle(&mut s, "Sol Ring");
            move_card(&mut s, ring, ZoneType::Graveyard);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let offered = has_action(
            &s,
            |a| matches!(a, Action::DeclareAttacker { permanent, .. } if *permanent == mate),
        );
        assert_eq!(offered, entered);
    }
}

#[test]
fn artifact_mmmenon_and_pangolin_grow_as_an_artifact_enters() {
    let mut s = cohort(&["Mm'menon, Uthros Exile", "Oreplate Pangolin", "Sol Ring"]);
    let exile = on_board(&mut s, "Mm'menon, Uthros Exile");
    let pangolin = on_board(&mut s, "Oreplate Pangolin");
    artifact_mana(&mut s);
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    cast_card(&mut s, ring);
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            cost_target(&mut s, exile);
        } else if has_action(&s, |a| matches!(a, Action::PayCost { .. })) {
            artifact_mana(&mut s);
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else if s.game().state.stack_objects.is_empty()
            && counters_of(&s, exile, CounterKind::PlusOnePlusOne) == 1
        {
            break;
        } else {
            s.step_action(0);
        }
    }
    assert_eq!(counters_of(&s, exile, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, pangolin, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn artifact_selfcraft_mechan_draws_only_when_it_sacrifices() {
    for sacrifices in [true, false] {
        let mut s = cohort(&["Selfcraft Mechan", "Sol Ring", "Gray Ogre"]);
        let ogre = on_board(&mut s, "Gray Ogre");
        on_board(&mut s, "Sol Ring");
        let held = hand_size(&s, 0);
        artifact_enter(&mut s, "Selfcraft Mechan");
        if sacrifices {
            for _ in 0..20 {
                if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                    break;
                }
                s.step_action(0);
            }
            cost_target(&mut s, ogre);
        } else {
            artifact_decline(&mut s);
        }
        settle(&mut s);
        assert_eq!(
            counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
            i32::from(sacrifices)
        );
        assert_eq!(hand_size(&s, 0), held + usize::from(sacrifices));
    }
}

#[test]
fn artifact_lithobraking_burns_every_creature_after_a_sacrifice() {
    let mut s = cohort(&["Lithobraking", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    result_cast(&mut s, "Lithobraking", "RRR");
    for _ in 0..30 {
        if s.game().state.suspended_decision.is_some() {
            artifact_select(&mut s);
        } else if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            break;
        } else {
            s.step_action(0);
        }
    }
    assert_eq!(named(&s, 0, "Lander Token"), 0);
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
}

#[test]
fn artifact_monoist_circuit_feeder_pumps_and_shrinks_by_artifact_count() {
    let mut s = cohort(&[
        "Monoist Circuit-Feeder",
        "Hill Giant",
        "Craw Wurm",
        "Sol Ring",
    ]);
    let mine = on_board(&mut s, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Craw Wurm");
    on_board(&mut s, "Sol Ring");
    enter_until_target(&mut s, "Monoist Circuit-Feeder");
    artifact_until_target(&mut s);
    cost_target(&mut s, mine);
    artifact_until_target(&mut s);
    cost_target(&mut s, theirs);
    settle(&mut s);
    // The Feeder and the Ring.
    assert_eq!(result_pt(&s, mine), (5, 3));
    assert_eq!(result_pt(&s, theirs), (6, 2));
}

#[test]
fn artifact_cerebral_download_surveils_the_artifact_count_then_draws() {
    let mut s = cohort(&["Cerebral Download", "Sol Ring"]);
    on_board(&mut s, "Sol Ring");
    let held = hand_size(&s, 0);
    result_cast(&mut s, "Cerebral Download", "UUUUU");
    for _ in 0..20 {
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            break;
        }
        s.step_action(0);
    }
    assert_eq!(hand_size(&s, 0), held + 3);
}

#[test]
fn artifact_scour_for_scrap_does_both() {
    let mut s = cohort(&["Scour for Scrap", "Sol Ring", "Hedron Archive"]);
    let archive = plant_in_graveyard(&mut s, 0, "Hedron Archive");
    let held = hand_size(&s, 0);
    result_cast(&mut s, "Scour for Scrap", "UUUU");
    // Both modes.
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::GraveyardCard(archive)));
            break;
        }
        if has_action(&s, |a| matches!(a, Action::ChooseMode { mode: 0, .. })) {
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
        }
    }
    for _ in 0..20 {
        if s.game().state.suspended_decision.is_some() {
            artifact_select(&mut s);
        } else if s.game().state.stack_objects.is_empty() {
            break;
        } else {
            s.step_action(0);
        }
    }
    assert_eq!(hand_size(&s, 0), held + 2);
}

#[test]
fn artifact_biotech_specialist_and_lightless_evangel_watch_sacrifices() {
    let mut s = cohort(&["Biotech Specialist", "Lightless Evangel"]);
    let evangel = on_board(&mut s, "Lightless Evangel");
    enter_and_settle(&mut s, "Biotech Specialist");
    let lander = s.battlefield_permanents_named(0, "Lander Token")[0];
    artifact_mana(&mut s);
    activate(&mut s, lander, 0);
    for _ in 0..30 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        } else if s.game().state.suspended_decision.is_some() {
            artifact_select(&mut s);
        } else if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            break;
        } else {
            s.step_action(0);
        }
    }
    assert_eq!(life(&s, 1), 18);
    assert_eq!(counters_of(&s, evangel, CounterKind::PlusOnePlusOne), 1);
}

/// The token attacks without having been declared and is sacrificed at end of
/// combat; declining pays nothing and makes nothing.
#[test]
fn artifact_kavaron_harrier_borrows_a_robot_for_one_combat() {
    for pays in [true, false] {
        let mut s = cohort(&["Kavaron Harrier"]);
        let harrier = on_board(&mut s, "Kavaron Harrier");
        attack(&mut s, harrier);
        artifact_mana(&mut s);
        if pays {
            artifact_pay(&mut s);
        } else {
            artifact_decline(&mut s);
        }
        settle(&mut s);
        assert_eq!(named(&s, 0, "Robot Token"), usize::from(pays));
        s.advance_to_step(StepKind::Main);
        settle(&mut s);
        assert_eq!(named(&s, 0, "Robot Token"), 0);
        assert_eq!(life(&s, 1), if pays { 16 } else { 18 });
    }
}

#[test]
fn artifact_hardlight_containment_exiles_until_it_leaves_and_wards() {
    let mut s = cohort(&["Hardlight Containment", "Sol Ring", "Gray Ogre"]);
    let ring = on_board(&mut s, "Sol Ring");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    result_cast(&mut s, "Hardlight Containment", "W");
    cost_target(&mut s, ring);
    artifact_until_target(&mut s);
    cost_target(&mut s, ogre);
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
    let aura = s.battlefield_permanents_named(0, "Hardlight Containment")[0];
    let object = s.game().state.permanents[aura].as_ref().unwrap().object;
    move_card(&mut s, object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 1);
}

#[test]
fn artifact_dubious_delicacy_shrinks_then_drains() {
    let mut s = cohort(&["Dubious Delicacy", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    enter_until_target(&mut s, "Dubious Delicacy");
    artifact_until_target(&mut s);
    cost_target(&mut s, wurm);
    settle(&mut s);
    assert_eq!(result_pt(&s, wurm), (3, 1));
    let food = s.battlefield_permanents_named(0, "Dubious Delicacy")[0];
    artifact_mana(&mut s);
    activate(&mut s, food, 1);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    settle(&mut s);
    assert_eq!(life(&s, 1), 17);
}

#[test]
fn artifact_nutrient_block_draws_when_eaten() {
    let mut s = cohort(&["Nutrient Block"]);
    let block = on_board(&mut s, "Nutrient Block");
    let held = hand_size(&s, 0);
    artifact_mana(&mut s);
    activate(&mut s, block, 0);
    settle(&mut s);
    assert_eq!((life(&s, 0), hand_size(&s, 0)), (23, held + 1));
}

#[test]
fn artifact_nanoform_sentinel_untaps_another_permanent_once() {
    let mut s = cohort(&["Nanoform Sentinel", "Sol Ring"]);
    let sentinel = on_board(&mut s, "Nanoform Sentinel");
    let ring = on_board(&mut s, "Sol Ring");
    s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = true;
    attack(&mut s, sentinel);
    artifact_until_target(&mut s);
    assert!(!offered_targets(&s).contains(&Target::Permanent(sentinel)));
    cost_target(&mut s, ring);
    settle(&mut s);
    assert!(!tapped(&s, ring));
}

// Oracle rulings for the third cohort.

fn ruling_pass_to_stack_empty(s: &mut Scenario) {
    for _ in 0..40 {
        if s.game().state.stack_objects.is_empty() {
            return;
        }
        s.step_action(0);
    }
    panic!("stack did not empty");
}

/// Pass until a card selection is pending.
fn ruling_until_cards(s: &mut Scenario) {
    for _ in 0..40 {
        if !offered_cards(s).is_empty() {
            return;
        }
        s.step_action(0);
    }
    panic!("no cards offered");
}

/// A shockland played from a Lightstall exile enters tapped even if 2 life
/// is paid.
#[test]
fn ruling_shockland_paid_still_enters_tapped() {
    for name in [
        "Breeding Pool",
        "Godless Shrine",
        "Sacred Foundry",
        "Stomping Ground",
        "Watery Grave",
    ] {
        let mut s = cohort(&["Lightstall Inquisitor", name]);
        clear_hand(&mut s, 1);
        let held = force_new_card_in_hand(&mut s, 1, name);
        tokens_cast(&mut s, "Lightstall Inquisitor");
        settle(&mut s);
        let exiled = s.game().state.zones.successor(held).unwrap();
        s.advance_to_active_step(1, StepKind::Main);
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == exiled),
        );
        for _ in 0..10 {
            if has_action(&s, |a| matches!(a, Action::Decline { .. })) {
                choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
                break;
            }
            s.step_action(0);
        }
        settle(&mut s);
        let land = s.battlefield_permanents_named(1, name)[0];
        assert!(tapped(&s, land), "{name}");
        assert_eq!(life(&s, 1), 18, "{name}");
    }
}

/// Two basic land types and no basic supertype: a basic land search passes it
/// by.
#[test]
fn ruling_shocklands_have_basic_types_but_are_not_basic() {
    for (name, types) in [
        ("Breeding Pool", ["Forest", "Island"]),
        ("Godless Shrine", ["Plains", "Swamp"]),
        ("Sacred Foundry", ["Mountain", "Plains"]),
        ("Stomping Ground", ["Mountain", "Forest"]),
        ("Watery Grave", ["Island", "Swamp"]),
    ] {
        let mut s = cohort(&["Biotech Specialist", name, "Forest"]);
        enter_and_settle(&mut s, "Biotech Specialist");
        let lander = s.battlefield_permanents_named(0, "Lander Token")[0];
        let land = force_new_card_in_hand(&mut s, 0, name);
        for subtype in types {
            assert!(
                s.game().state[land]
                    .subtypes
                    .iter()
                    .any(|held| held.to_string() == subtype),
                "{name} is a {subtype}"
            );
        }
        let shock = move_card(&mut s, land, ZoneType::Library);
        artifact_mana(&mut s);
        activate(&mut s, lander, 0);
        ruling_until_cards(&mut s);
        assert!(!offered_cards(&s).contains(&shock), "{name}");
    }
}

/// Lands and creatures that enter beside the permanent are not yet there to
/// be counted or modified.
#[test]
fn ruling_bioengineered_future_misses_creatures_entering_with_it() {
    let mut s = cohort(&[
        "Brought Back",
        "Bioengineered Future",
        "Gray Ogre",
        "Forest",
    ]);
    enter_and_settle(&mut s, "Forest");
    let mut dead = Vec::new();
    for name in ["Bioengineered Future", "Gray Ogre"] {
        let permanent = on_board(&mut s, name);
        let card = card_of(&s, permanent);
        dead.push(move_card(&mut s, card, ZoneType::Graveyard));
    }
    result_cast(&mut s, "Brought Back", "WW");
    for card in dead {
        assert!(s.choose_target(Target::GraveyardCard(card)));
    }
    settle(&mut s);
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(named(&s, 0, "Bioengineered Future"), 1);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn ruling_luxknight_ignores_permanents_entering_with_it() {
    let mut s = cohort(&[
        "Brought Back",
        "Luxknight Breacher",
        "Gray Ogre",
        "Sol Ring",
    ]);
    let mut dead = Vec::new();
    for name in ["Luxknight Breacher", "Gray Ogre"] {
        let permanent = on_board(&mut s, name);
        let card = card_of(&s, permanent);
        dead.push(move_card(&mut s, card, ZoneType::Graveyard));
    }
    on_board(&mut s, "Sol Ring");
    result_cast(&mut s, "Brought Back", "WW");
    for card in dead {
        assert!(s.choose_target(Target::GraveyardCard(card)));
    }
    settle(&mut s);
    let knight = s.battlefield_permanents_named(0, "Luxknight Breacher")[0];
    // Only the Sol Ring that was already there.
    assert_eq!(counters_of(&s, knight, CounterKind::PlusOnePlusOne), 1);
}

/// "The value of X is calculated only once": what is taken or offered does not
/// follow the board afterwards.
#[test]
fn ruling_cerebral_download_x_is_fixed_as_it_resolves() {
    let mut s = cohort(&["Cerebral Download", "Sol Ring"]);
    let rings = [on_board(&mut s, "Sol Ring"), on_board(&mut s, "Sol Ring")];
    result_cast(&mut s, "Cerebral Download", "UUUUU");
    ruling_until_cards(&mut s);
    assert_eq!(offered_cards(&s).len(), 2);
    let card = card_of(&s, rings[0]);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(offered_cards(&s).len(), 2);
}

#[test]
fn ruling_famished_worldsire_x_is_fixed_as_the_trigger_resolves() {
    let mut s = cohort(&["Famished Worldsire", "Forest"]);
    let land = on_board(&mut s, "Forest");
    let land = card_of(&s, land);
    tokens_cast(&mut s, "Famished Worldsire");
    select_card(&mut s, land);
    for _ in 0..40 {
        if s.battlefield_permanents_named(0, "Famished Worldsire")
            .len()
            == 1
            && !offered_cards(&s).is_empty()
        {
            break;
        }
        s.step_action(0);
    }
    assert_eq!(offered_cards(&s).len(), 3);
    let giant = s.battlefield_permanents_named(0, "Famished Worldsire")[0];
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 9);
    assert_eq!(offered_cards(&s).len(), 3);
}

#[test]
fn ruling_famished_worldsire_may_sacrifice_no_lands() {
    let mut s = cohort(&["Famished Worldsire", "Forest"]);
    on_board(&mut s, "Forest");
    tokens_cast(&mut s, "Famished Worldsire");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(named(&s, 0, "Forest"), 1);
    assert_eq!(named(&s, 0, "Famished Worldsire"), 0);
}

/// X counts the board as Focus Fire resolves, not as it was cast.
#[test]
fn ruling_focus_fire_x_is_read_at_resolution() {
    let mut s = cohort(&["Focus Fire", "Hill Giant", "Gray Ogre"]);
    let attacker = on_board(&mut s, "Hill Giant");
    set_counters(&mut s, attacker, CounterKind::PlusOnePlusOne, 4);
    attack(&mut s, attacker);
    artifact_mana(&mut s);
    let card = force_new_card_in_hand(&mut s, 0, "Focus Fire");
    cast_card(&mut s, card);
    cost_target(&mut s, attacker);
    on_board(&mut s, "Gray Ogre");
    settle(&mut s);
    on_board(&mut s, "Gray Ogre");
    // 2 + the Giant + the Ogre that arrived before resolution.
    assert_eq!(
        s.game().state.permanents[attacker].as_ref().unwrap().damage,
        4
    );
}

#[test]
fn ruling_monoist_circuit_feeder_x_is_fixed_as_it_resolves() {
    let mut s = cohort(&[
        "Monoist Circuit-Feeder",
        "Hill Giant",
        "Craw Wurm",
        "Sol Ring",
    ]);
    let mine = on_board(&mut s, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Craw Wurm");
    enter_until_target(&mut s, "Monoist Circuit-Feeder");
    artifact_until_target(&mut s);
    cost_target(&mut s, mine);
    artifact_until_target(&mut s);
    cost_target(&mut s, theirs);
    settle(&mut s);
    on_board(&mut s, "Sol Ring");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(result_pt(&s, mine), (4, 3));
    assert_eq!(result_pt(&s, theirs), (6, 3));
}

#[test]
fn ruling_monoist_circuit_feeder_keeps_the_legal_target() {
    let mut s = cohort(&["Monoist Circuit-Feeder", "Hill Giant", "Craw Wurm"]);
    let mine = on_board(&mut s, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Craw Wurm");
    enter_until_target(&mut s, "Monoist Circuit-Feeder");
    artifact_until_target(&mut s);
    cost_target(&mut s, mine);
    artifact_until_target(&mut s);
    cost_target(&mut s, theirs);
    let card = card_of(&s, mine);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(result_pt(&s, theirs), (6, 3));
}

/// With no opposing creature there is no second target, so nothing happens.
#[test]
fn ruling_monoist_circuit_feeder_needs_both_targets() {
    let mut s = cohort(&["Monoist Circuit-Feeder", "Hill Giant"]);
    let mine = on_board(&mut s, "Hill Giant");
    enter_and_settle(&mut s, "Monoist Circuit-Feeder");
    assert_eq!(result_pt(&s, mine), (3, 3));
}

#[test]
fn ruling_invasive_maneuvers_checks_spacecraft_at_resolution() {
    let mut s = cohort(&["Invasive Maneuvers", "Wurmwall Sweeper", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let sweeper = on_board(&mut s, "Wurmwall Sweeper");
    result_cast(&mut s, "Invasive Maneuvers", "RR");
    cost_target(&mut s, wurm);
    let card = card_of(&s, sweeper);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[wurm].as_ref().unwrap().damage, 3);
}

#[test]
fn ruling_cosmogoyf_counts_itself_in_exile() {
    let mut s = cohort(&["Cosmogoyf"]);
    let card = force_new_card_in_hand(&mut s, 0, "Cosmogoyf");
    let exiled = move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.game().object_pt(exiled), (1, 2));
}

#[test]
fn ruling_emissary_escort_has_no_power_off_the_battlefield() {
    let mut s = cohort(&["Emissary Escort", "Hedron Archive"]);
    on_board(&mut s, "Hedron Archive");
    let card = force_new_card_in_hand(&mut s, 0, "Emissary Escort");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.game().object_pt(card).0, 0);
}

/// Food named by Ragost is any Food artifact, including these two cards.
#[test]
fn ruling_ragost_eats_food_cards() {
    for food in ["Dubious Delicacy", "Nutrient Block"] {
        let mut s = cohort(&["Ragost, Deft Gastronaut", food]);
        let ragost = on_board(&mut s, "Ragost, Deft Gastronaut");
        clear_summoning_sickness(&mut s, ragost);
        on_board(&mut s, food);
        artifact_mana(&mut s);
        activate(&mut s, ragost, 0);
        settle(&mut s);
        assert_eq!((life(&s, 1), named(&s, 0, food)), (17, 0), "{food}");
    }
}

/// One Food pays one cost: eating it for its own ability leaves Ragost none.
#[test]
fn ruling_one_food_pays_one_cost() {
    for (food, index) in [("Dubious Delicacy", 1), ("Nutrient Block", 0)] {
        let mut s = cohort(&["Ragost, Deft Gastronaut", food]);
        let ragost = on_board(&mut s, "Ragost, Deft Gastronaut");
        clear_summoning_sickness(&mut s, ragost);
        let held = on_board(&mut s, food);
        artifact_mana(&mut s);
        assert!(offers_ability(&mut s, ragost, 0));
        activate(&mut s, held, index);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        }
        assert_eq!(named(&s, 0, food), 0, "{food} is paid on activation");
        ruling_pass_to_stack_empty(&mut s);
        assert!(!offers_ability(&mut s, ragost, 0), "{food}");
    }
}

/// Ragost that is also an artifact is a Food, with the Food ability.
#[test]
fn ruling_ragost_as_an_artifact_is_a_food() {
    let mut s = cohort(&["Ragost, Deft Gastronaut"]);
    let ragost = on_board(&mut s, "Ragost, Deft Gastronaut");
    clear_summoning_sickness(&mut s, ragost);
    artifact_mana(&mut s);
    assert!(!offers_ability(&mut s, ragost, 0));
    until_end_of_turn(
        &mut s,
        ragost,
        Modification::AddTypes(vec![managym::state::card::CardType::Artifact]),
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offers_ability(&mut s, ragost, 0), "it can eat itself");
    assert!(
        offers_ability(&mut s, ragost, 1),
        "and has the Food ability"
    );
}

#[test]
fn ruling_frenzied_baloth_beats_protection() {
    let mut s = cohort(&["Frenzied Baloth", "Progenitus"]);
    let baloth = on_board(&mut s, "Frenzied Baloth");
    let hydra = s.force_permanent_on_battlefield(1, "Progenitus");
    clear_summoning_sickness(&mut s, baloth);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, baloth);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    });
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(s.game().state.permanents[hydra].as_ref().unwrap().damage, 3);
}

/// A redirection never says "prevent", so it still takes the combat damage.
#[test]
fn ruling_frenzied_baloth_leaves_redirection_alone() {
    let mut s = cohort(&["Frenzied Baloth", "With Great Power . . .", "Craw Wurm"]);
    let baloth = on_board(&mut s, "Frenzied Baloth");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.pass_priority();
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "WWWWWW");
    let aura = force_new_card_in_hand(&mut s, 1, "With Great Power . . .");
    cast_card(&mut s, aura);
    cost_target(&mut s, wurm);
    settle(&mut s);
    clear_summoning_sickness(&mut s, baloth);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, baloth);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.step_action(
        s.action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::DeclareBlocker { attacker: None, .. }))
            .unwrap(),
    );
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(life(&s, 1), 20);
    assert_eq!(s.game().state.permanents[wurm].as_ref().unwrap().damage, 3);
}

/// Countering still does its other work against an uncounterable spell.
#[test]
fn ruling_frenzied_baloth_counter_keeps_its_other_effects() {
    let mut s = cohort(&["Frenzied Baloth", "Divert Disaster"]);
    s.set_player_mana_pool(0, "GG");
    let card = force_new_card_in_hand(&mut s, 0, "Frenzied Baloth");
    cast_card(&mut s, card);
    let spell = top_spell(&s).object;
    choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    s.set_player_mana_pool(1, "UU");
    let disaster = force_new_card_in_hand(&mut s, 1, "Divert Disaster");
    s.set_player_mana_pool(0, "RR");
    cast_card(&mut s, disaster);
    assert!(s.choose_target(Target::StackSpell(spell)));
    for _ in 0..20 {
        if has_action(&s, |a| matches!(a, Action::PayCost { .. })) {
            break;
        }
        s.step_action(0);
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(named(&s, 0, "Frenzied Baloth"), 1);
    assert_eq!(named(&s, 1, "Lander Token"), 1);
}

#[test]
fn ruling_hardlight_leaving_first_exiles_nothing() {
    let mut s = cohort(&["Hardlight Containment", "Sol Ring", "Gray Ogre"]);
    let ring = on_board(&mut s, "Sol Ring");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    result_cast(&mut s, "Hardlight Containment", "W");
    cost_target(&mut s, ring);
    artifact_until_target(&mut s);
    cost_target(&mut s, ogre);
    let aura = s.battlefield_permanents_named(0, "Hardlight Containment")[0];
    let aura = card_of(&s, aura);
    move_card(&mut s, aura, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 1);
}

/// The graveyard permission changes neither timing nor what a card there can
/// do.
#[test]
fn ruling_icetill_explorer_keeps_land_timing_and_graveyard_abilities() {
    let mut s = cohort(&["Icetill Explorer", "Forest", "Night Market"]);
    on_board(&mut s, "Icetill Explorer");
    clear_hand(&mut s, 0);
    let buried = plant_in_graveyard(&mut s, 0, "Forest");
    plant_in_graveyard(&mut s, 0, "Night Market");
    artifact_mana(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    let plays = |s: &Scenario| {
        has_action(
            s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == buried),
        )
    };
    assert!(plays(&s));
    assert!(
        !has_action(&s, |a| matches!(a, Action::ActivateAbility { .. })),
        "no cycling from the graveyard"
    );
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(!plays(&s), "not outside a main phase");
}

/// Two Explorers give two additional land plays.
#[test]
fn ruling_icetill_explorer_land_plays_add_up() {
    let mut s = cohort(&["Icetill Explorer", "Forest"]);
    on_board(&mut s, "Icetill Explorer");
    on_board(&mut s, "Icetill Explorer");
    clear_hand(&mut s, 0);
    for index in 0..4 {
        let land = force_new_card_in_hand(&mut s, 0, "Forest");
        s.game_mut().scenario_refresh_priority().unwrap();
        let offered = has_action(
            &s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == land),
        );
        assert_eq!(offered, index < 3, "land {index}");
        if offered {
            choose(
                &mut s,
                |a| matches!(a, Action::PlayLand { object, .. } if *object == land),
            );
            settle(&mut s);
        }
    }
}

#[test]
fn ruling_memorial_vault_play_keeps_timing() {
    let mut s = cohort(&["Memorial Vault", "Sol Ring", "Forest"]);
    let vault = on_board(&mut s, "Memorial Vault");
    on_board(&mut s, "Sol Ring");
    pin_top(&mut s, &["Forest", "Forest"]);
    clear_hand(&mut s, 0);
    activate(&mut s, vault, 0);
    settle(&mut s);
    let plays = |s: &Scenario| has_action(s, |a| matches!(a, Action::PlayLand { .. }));
    assert!(plays(&s));
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(!plays(&s));
}

#[test]
fn ruling_mental_modulation_illegal_target_draws_nothing() {
    let mut s = cohort(&["Mental Modulation", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    let held = hand_size(&s, 0);
    result_cast(&mut s, "Mental Modulation", "UU");
    cost_target(&mut s, ogre);
    let card = card_of(&s, ogre);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(hand_size(&s, 0), held);
}

#[test]
fn ruling_moonlit_copies_of_a_legend_keep_one() {
    let mut s = cohort(&[
        "Moonlit Meditation",
        "Alpharael, Stonechosen",
        "Dragon Fodder",
    ]);
    let host = on_board(&mut s, "Alpharael, Stonechosen");
    meditate(&mut s, host);
    tokens_cast(&mut s, "Dragon Fodder");
    accept_replacement(&mut s);
    for _ in 0..10 {
        if s.game().state.suspended_decision.is_some() {
            s.step_action(0);
        }
    }
    settle(&mut s);
    assert_eq!(named(&s, 0, "Alpharael, Stonechosen"), 1);
    assert_eq!(named(&s, 0, "Goblin Token"), 0);
}

/// The copy is made first, so it takes Harrier's "tapped and attacking".
#[test]
fn ruling_moonlit_applies_before_tapped_and_attacking() {
    let mut s = cohort(&["Moonlit Meditation", "Kavaron Harrier", "Hill Giant"]);
    let host = on_board(&mut s, "Hill Giant");
    meditate(&mut s, host);
    let harrier = on_board(&mut s, "Kavaron Harrier");
    attack(&mut s, harrier);
    artifact_mana(&mut s);
    artifact_pay(&mut s);
    for _ in 0..10 {
        if replacement_offered(&s) {
            break;
        }
        s.step_action(0);
    }
    accept_replacement(&mut s);
    settle(&mut s);
    let giants = s.battlefield_permanents_named(0, "Hill Giant");
    assert_eq!(giants.len(), 2);
    let copy = giants.into_iter().find(|&giant| giant != host).unwrap();
    assert!(tapped(&s, copy));
    s.advance_to_step(StepKind::Main);
    settle(&mut s);
    // Harrier's 2 and the copy's 3.
    assert_eq!(life(&s, 1), 15);
}

#[test]
fn ruling_mutinous_massacre_untaps_and_hastes_your_own() {
    let mut s = cohort(&["Mutinous Massacre", "Hill Giant"]);
    // Mana value 4 survives "odd".
    let mine = on_board(&mut s, "Hill Giant");
    s.game_mut().state.permanents[mine].as_mut().unwrap().tapped = true;
    result_cast(&mut s, "Mutinous Massacre", "BBBRRRR");
    for _ in 0..20 {
        if has_action(&s, |a| matches!(a, Action::ChooseMode { .. })) {
            break;
        }
        s.step_action(0);
    }
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    settle(&mut s);
    assert!(!tapped(&s, mine));
    assert!(keywords(&s, mine).has(Keyword::Haste));
}

#[test]
fn ruling_selfcraft_reflexive_illegal_target_draws_nothing() {
    let mut s = cohort(&["Selfcraft Mechan", "Sol Ring", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    on_board(&mut s, "Sol Ring");
    let held = hand_size(&s, 0);
    artifact_enter(&mut s, "Selfcraft Mechan");
    artifact_until_target(&mut s);
    cost_target(&mut s, ogre);
    let card = card_of(&s, ogre);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Sol Ring"), 0);
    assert_eq!(hand_size(&s, 0), held);
}

#[test]
fn ruling_singularity_rupture_with_an_illegal_player_does_nothing() {
    let mut s = cohort(&["Singularity Rupture", "Gray Ogre", "Crystal Barricade"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let before = library_size(&s, 1);
    result_cast(&mut s, "Singularity Rupture", "UBBBBB");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 1);
    // Only the Barricade left the library.
    assert_eq!(library_size(&s, 1), before - 1);
}

/// Sothera, animated, is destroyed along with another creature: its first
/// ability triggers for each of them.
#[test]
fn ruling_sothera_triggers_when_it_leaves_with_the_creature() {
    let mut s = cohort(&[
        "Zero Point Ballad",
        "Sothera, the Supervoid",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    let sothera = on_board(&mut s, "Sothera, the Supervoid");
    on_board(&mut s, "Gray Ogre");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(1, "Craw Wurm");
    }
    until_end_of_turn(
        &mut s,
        sothera,
        Modification::AddTypes(vec![managym::state::card::CardType::Creature]),
    );
    set_counters(&mut s, sothera, CounterKind::PlusOnePlusOne, 1);
    result_cast(&mut s, "Zero Point Ballad", "BBBB");
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == 3),
    );
    settle(&mut s);
    assert_eq!(named(&s, 0, "Sothera, the Supervoid"), 0);
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
    assert_eq!(named(&s, 1, "Craw Wurm"), 1);
}

#[test]
fn ruling_sothera_end_step_needs_a_creatureless_player() {
    let mut s = cohort(&["Sothera, the Supervoid", "Gray Ogre"]);
    on_board(&mut s, "Sothera, the Supervoid");
    on_board(&mut s, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_step(StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn ruling_sunstar_chaplain_end_step_needs_two_tapped_creatures() {
    let mut s = cohort(&["Sunstar Chaplain", "Gray Ogre"]);
    let chaplain = on_board(&mut s, "Sunstar Chaplain");
    let ogre = on_board(&mut s, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.advance_to_step(StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(
        counters_of(&s, chaplain, CounterKind::PlusOnePlusOne)
            + counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
        0
    );
}

/// The emblem's animation sets base 0/0, which neither crewing nor station
/// overwrites, and takes nothing away.
#[test]
fn ruling_tezzeret_emblem_sets_base_size_that_stays() {
    for (name, station) in [("Smuggler's Copter", false), ("Wurmwall Sweeper", true)] {
        let mut s = cohort(&["Tezzeret, Cruel Captain", name, "Hill Giant"]);
        let tezzeret = enter_and_settle(&mut s, "Tezzeret, Cruel Captain");
        let tezzeret = s.game().state.permanent_of(tezzeret).unwrap();
        set_counters(&mut s, tezzeret, CounterKind::Loyalty, 7);
        let artifact = on_board(&mut s, name);
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, tezzeret, 2);
        settle(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        cost_target(&mut s, artifact);
        settle(&mut s);
        assert_eq!(result_pt(&s, artifact), (3, 3), "{name}");
        if station {
            set_counters(&mut s, artifact, CounterKind::Charge, 4);
            s.game_mut().scenario_refresh_priority().unwrap();
        } else {
            let crew = on_board(&mut s, "Hill Giant");
            clear_summoning_sickness(&mut s, crew);
            s.game_mut().scenario_refresh_priority().unwrap();
            activate(&mut s, artifact, 0);
            for _ in 0..4 {
                if s.action_space().kind == ActionSpaceKind::Priority {
                    break;
                }
                s.step_action(0);
            }
            settle(&mut s);
        }
        assert_eq!(result_pt(&s, artifact), (3, 3), "{name}");
        let view = s.game().characteristics(artifact);
        assert!(view.keywords.has(Keyword::Flying) || station, "{name}");
    }
}

#[test]
fn ruling_endstone_draws_above_a_spell_even_if_it_is_countered() {
    let mut s = cohort(&["The Endstone", "Gray Ogre", "Counterspell"]);
    on_board(&mut s, "The Endstone");
    clear_hand(&mut s, 0);
    result_cast(&mut s, "Gray Ogre", "RRR");
    let spell = top_spell(&s).object;
    choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    s.set_player_mana_pool(1, "UU");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
    assert_eq!(hand_size(&s, 0), 1);
}

/// Setting a life total is a gain, which replacements see.
#[test]
fn ruling_endstone_gain_is_replaceable() {
    let mut s = cohort(&["The Endstone", "Angel of Vitality"]);
    on_board(&mut s, "The Endstone");
    on_board(&mut s, "Angel of Vitality");
    set_life(&mut s, 0, 4);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    // 6 gained, plus the Angel's 1.
    assert_eq!(life(&s, 0), 11);
}

#[test]
fn ruling_uthros_psionicist_counts_its_own_cast() {
    let mut s = cohort(&["Uthros Psionicist", "Gray Ogre"]);
    result_cast(&mut s, "Uthros Psionicist", "UUUU");
    settle(&mut s);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(affordable(&mut s, 0, ogre, "R"));
}

#[test]
fn ruling_requiem_monolith_triggers_on_lethal_damage() {
    let mut s = cohort(&["Requiem Monolith", "Gray Ogre", "Lightning Bolt"]);
    let monolith = on_board(&mut s, "Requiem Monolith");
    let ogre = on_board(&mut s, "Gray Ogre");
    activate(&mut s, monolith, 0);
    cost_target(&mut s, ogre);
    for _ in 0..20 {
        if has_action(&s, |a| matches!(a, Action::PayCost { .. })) {
            break;
        }
        s.step_action(0);
    }
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    let held = hand_size(&s, 0);
    result_cast(&mut s, "Lightning Bolt", "R");
    cost_target(&mut s, ogre);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
    assert_eq!((hand_size(&s, 0), life(&s, 0)), (held + 3, 17));
}

/// Two blockers deal damage at once: one trigger for the total.
#[test]
fn ruling_requiem_monolith_triggers_once_for_the_total() {
    let mut s = cohort(&["Requiem Monolith", "Craw Wurm", "Gray Ogre"]);
    let monolith = on_board(&mut s, "Requiem Monolith");
    let wurm = on_board(&mut s, "Craw Wurm");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    activate(&mut s, monolith, 0);
    cost_target(&mut s, wurm);
    for _ in 0..20 {
        if has_action(&s, |a| matches!(a, Action::PayCost { .. })) {
            break;
        }
        s.step_action(0);
    }
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    let held = hand_size(&s, 0);
    clear_summoning_sickness(&mut s, wurm);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, wurm);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    for _ in 0..2 {
        choose(&mut s, |a| {
            matches!(
                a,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        });
    }
    s.advance_to_step(StepKind::Main);
    settle(&mut s);
    assert_eq!((hand_size(&s, 0), life(&s, 0)), (held + 4, 16));
}

/// The free copy's X is 0: Mind Twist takes nothing and asks for no X.
#[test]
fn ruling_roving_actuator_free_cast_has_x_zero() {
    let mut s = cohort(&["Roving Actuator", "Mind Twist", "Sol Ring"]);
    let ring = on_board(&mut s, "Sol Ring");
    let ring = card_of(&s, ring);
    move_card(&mut s, ring, ZoneType::Graveyard);
    let twist = plant_in_graveyard(&mut s, 0, "Mind Twist");
    let held = hand_size(&s, 1);
    enter_until_target(&mut s, "Roving Actuator");
    assert!(s.choose_target(Target::GraveyardCard(twist)));
    let mut cast = false;
    for _ in 0..40 {
        assert!(
            !has_action(&s, |a| matches!(a, Action::ChooseMode { .. })),
            "no X to choose"
        );
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
            cast = true;
        } else if cast && s.game().state.stack_objects.is_empty() {
            break;
        } else {
            s.step_action(0);
        }
    }
    assert!(cast);
    assert_eq!(hand_size(&s, 1), held);
}

#[test]
fn ruling_roving_actuator_copy_may_be_declined() {
    let mut s = cohort(&["Roving Actuator", "Lightning Bolt", "Sol Ring"]);
    let ring = on_board(&mut s, "Sol Ring");
    let ring = card_of(&s, ring);
    move_card(&mut s, ring, ZoneType::Graveyard);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    enter_until_target(&mut s, "Roving Actuator");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    artifact_decline(&mut s);
    settle(&mut s);
    assert_eq!(life(&s, 1), 20);
    assert!(s.game().state.stack_objects.is_empty());
}

/// A free cast cannot take another alternative cost but still owes its
/// additional costs.
#[test]
fn ruling_free_cast_still_pays_additional_costs() {
    let mut s = cohort(&["Weftwalking", "Embrace Oblivion", "Sol Ring", "Gray Ogre"]);
    on_board(&mut s, "Weftwalking");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Embrace Oblivion");
    assert!(!affordable(&mut s, 0, spell, ""), "nothing to sacrifice");
    on_board(&mut s, "Sol Ring");
    s.set_player_mana_pool(0, "");
    cast_card(&mut s, spell);
    cost_target(&mut s, victim);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Sol Ring"), 0);
    assert_eq!(named(&s, 1, "Gray Ogre"), 0);
}

#[test]
fn ruling_rust_harvester_illegal_target_gets_no_counter() {
    let mut s = cohort(&["Rust Harvester", "Sol Ring", "Gray Ogre"]);
    let robot = on_board(&mut s, "Rust Harvester");
    clear_summoning_sickness(&mut s, robot);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Sol Ring");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    cost_target(&mut s, victim);
    let card = card_of(&s, victim);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(counters_of(&s, robot, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn ruling_rust_harvester_deals_last_known_power_after_leaving() {
    let mut s = cohort(&["Rust Harvester", "Sol Ring"]);
    let robot = on_board(&mut s, "Rust Harvester");
    clear_summoning_sickness(&mut s, robot);
    set_counters(&mut s, robot, CounterKind::PlusOnePlusOne, 2);
    plant_in_graveyard(&mut s, 0, "Sol Ring");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    let power = result_pt(&s, robot).0;
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    for _ in 0..10 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        s.step_action(0);
    }
    let card = card_of(&s, robot);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(life(&s, 1), 20 - power);
}

#[test]
fn ruling_two_samis_each_grant_affinity() {
    let mut s = cohort(&["Sami, Wildcat Captain", "Sol Ring", "Craw Wurm"]);
    let wurm = force_new_card_in_hand(&mut s, 0, "Craw Wurm");
    on_board(&mut s, "Sol Ring");
    on_board(&mut s, "Sol Ring");
    on_board(&mut s, "Sami, Wildcat Captain");
    on_board(&mut s, "Sami, Wildcat Captain");
    // {4}{G}{G} less 2 + 2.
    assert!(affordable(&mut s, 0, wurm, "GG"));
}

/// A Food by Ragost's grant is still an artifact with its own mana ability.
#[test]
fn ruling_ragost_foods_keep_their_abilities() {
    let mut s = cohort(&["Ragost, Deft Gastronaut", "Sol Ring", "Gray Ogre"]);
    on_board(&mut s, "Ragost, Deft Gastronaut");
    on_board(&mut s, "Sol Ring");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    // {2} comes from the Ring.
    assert!(affordable(&mut s, 0, ogre, "R"));
}

/// The token that enters attacking may attack a planeswalker its source is
/// not attacking.
#[test]
fn ruling_kavaron_harrier_token_picks_what_it_attacks() {
    let mut s = cohort(&["Kavaron Harrier", "Tezzeret, Cruel Captain"]);
    let harrier = on_board(&mut s, "Kavaron Harrier");
    let walker = s.force_permanent_on_battlefield(1, "Tezzeret, Cruel Captain");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    clear_summoning_sickness(&mut s, harrier);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(managym::flow::combat::AttackTarget::Player(_)), .. } if *permanent == harrier),
    );
    artifact_mana(&mut s);
    artifact_pay(&mut s);
    assert!(offered_targets(&s).contains(&Target::Player(PlayerId(1))));
    cost_target(&mut s, walker);
    settle(&mut s);
    s.advance_to_step(StepKind::EndOfCombat);
    // Harrier's 2 hits the player, the Robot's 2 the planeswalker.
    assert_eq!(life(&s, 1), 18);
    assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 2);
}

#[test]
fn ruling_chorale_creature_picks_what_it_attacks() {
    let mut s = cohort(&[
        "Chorale of the Void",
        "Gray Ogre",
        "Hill Giant",
        "Tezzeret, Cruel Captain",
    ]);
    let host = on_board(&mut s, "Gray Ogre");
    clear_summoning_sickness(&mut s, host);
    let walker = s.force_permanent_on_battlefield(1, "Tezzeret, Cruel Captain");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let theirs = plant_in_graveyard(&mut s, 1, "Hill Giant");
    result_cast(&mut s, "Chorale of the Void", "BBBB");
    cost_target(&mut s, host);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(managym::flow::combat::AttackTarget::Player(_)), .. } if *permanent == host),
    );
    artifact_until_target(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(theirs)));
    artifact_until_target(&mut s);
    cost_target(&mut s, walker);
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(life(&s, 1), 18);
    assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 1);
}

/// CR 614.1a, 616.1: Quina's added Frog and Moonlit's copies apply in either
/// order; only a Frog added first is replaced (Phase
/// `appended_token_batch_replacement_order.rs`).
#[test]
fn tokens_moonlit_and_an_added_frog_follow_the_chosen_order() {
    let position = || {
        let mut s = cohort(&[
            "Moonlit Meditation",
            "Hill Giant",
            "Dragon Fodder",
            "Quina, Qu Gourmet",
        ]);
        let host = on_board(&mut s, "Hill Giant");
        meditate(&mut s, host);
        on_board(&mut s, "Quina, Qu Gourmet");
        tokens_cast(&mut s, "Dragon Fodder");
        assert!(replacement_offered(&s));
        s
    };
    let tokens = |s: &Scenario| {
        (
            named(s, 0, "Hill Giant") - 1,
            named(s, 0, "Goblin Token"),
            named(s, 0, "Frog Token"),
        )
    };
    let pick = |s: &mut Scenario, index: usize| {
        choose(
            s,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == index),
        )
    };

    // Moonlit first: two copies, then Quina adds her Frog.
    let mut s = position();
    pick(&mut s, 0);
    settle(&mut s);
    assert_eq!(tokens(&s), (2, 0, 1));

    // Quina first: the Frog joins the creation Moonlit is then asked about.
    for (accept, expected) in [(true, (3, 0, 0)), (false, (0, 2, 1))] {
        let mut s = position();
        pick(&mut s, 1);
        assert!(replacement_offered(&s));
        if accept {
            accept_replacement(&mut s);
        } else {
            decline_replacement(&mut s);
        }
        settle(&mut s);
        assert_eq!(tokens(&s), expected, "accept={accept}");
    }
}

/// "The first time you would create tokens" is the player's: a second Moonlit
/// arriving after a creation has no window of its own.
#[test]
fn tokens_moonlit_window_is_per_player() {
    let mut s = cohort(&[
        "Moonlit Meditation",
        "Hill Giant",
        "Gray Ogre",
        "Dragon Fodder",
    ]);
    let giant = on_board(&mut s, "Hill Giant");
    let ogre = on_board(&mut s, "Gray Ogre");
    meditate(&mut s, giant);
    tokens_cast(&mut s, "Dragon Fodder");
    accept_replacement(&mut s);
    settle(&mut s);

    meditate(&mut s, ogre);
    tokens_cast(&mut s, "Dragon Fodder");
    assert!(!replacement_offered(&s));
    assert_eq!(named(&s, 0, "Goblin Token"), 2);
    assert_eq!(named(&s, 0, "Gray Ogre"), 1);
}

/// Tezzeret's 0 untaps either type and counters only what is an artifact
/// creature as it resolves (Phase `mid_ability_conditions.rs`).
#[test]
fn result_tezzeret_zero_counters_only_artifact_creatures() {
    for (name, retyped, counters) in [
        ("Edge Rover", false, 1),
        ("Sol Ring", false, 0),
        ("Gray Ogre", false, 0),
        ("Edge Rover", true, 0),
    ] {
        let mut s = cohort(&["Tezzeret, Cruel Captain", name]);
        let tezzeret = enter_and_settle(&mut s, "Tezzeret, Cruel Captain");
        let tezzeret = s.game().state.permanent_of(tezzeret).unwrap();
        let target = on_board(&mut s, name);
        s.game_mut().state.permanents[target]
            .as_mut()
            .unwrap()
            .tapped = true;
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, tezzeret, 0);
        cost_target(&mut s, target);
        if retyped {
            until_end_of_turn(
                &mut s,
                target,
                Modification::SetTypes {
                    types: vec![managym::state::card::CardType::Creature],
                    subtypes: vec![],
                },
            );
        }
        settle(&mut s);
        assert!(!tapped(&s, target), "{name} {retyped}");
        assert_eq!(
            counters_of(&s, target, CounterKind::PlusOnePlusOne),
            counters,
            "{name} {retyped}"
        );
    }
}

/// Sothera's edict is the opponent's choice, among their own creatures (Phase
/// `issue_5983_sothera_dies_edict.rs`).
#[test]
fn result_sothera_lets_the_opponent_choose() {
    let mut s = cohort(&[
        "Sothera, the Supervoid",
        "Gray Ogre",
        "Hill Giant",
        "Craw Wurm",
        "Lightning Bolt",
    ]);
    on_board(&mut s, "Sothera, the Supervoid");
    let mine = on_board(&mut s, "Gray Ogre");
    on_board(&mut s, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm = crate::support::inspect::card_of(&s, wurm);
    result_cast(&mut s, "Lightning Bolt", "R");
    cost_target(&mut s, mine);
    for _ in 0..10 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.step_action(0);
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(offered_cards(&s).len(), 2);
    select_card(&mut s, wurm);
    settle(&mut s);
    assert_eq!(named(&s, 1, "Craw Wurm"), 0);
    assert_eq!(named(&s, 1, "Hill Giant"), 1);
    assert_eq!(named(&s, 0, "Gray Ogre"), 1);
}

/// "That creature" is nothing when no target was chosen (Phase
/// `reflexive_if_rider.rs`).
#[test]
fn result_fallers_faithful_with_no_target_draws_nothing() {
    let mut s = cohort(&["Faller's Faithful", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let held = [hand_size(&s, 0), hand_size(&s, 1)];
    result_cast(&mut s, "Faller's Faithful", "BBB");
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            break;
        }
        s.step_action(0);
    }
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(named(&s, 1, "Gray Ogre"), 1);
    assert_eq!([hand_size(&s, 0), hand_size(&s, 1)], held);
}

/// "That token" is the Lander this Landseeker made, no other (Phase
/// `kav_landseeker_delayed_sacrifice.rs`).
#[test]
fn result_kav_landseeker_leaves_other_landers() {
    let mut s = cohort(&["Kav Landseeker", "Bioengineered Future"]);
    enter_and_settle(&mut s, "Bioengineered Future");
    let other = s.battlefield_permanents_named(0, "Lander Token")[0];
    enter_and_settle(&mut s, "Kav Landseeker");
    assert_eq!(named(&s, 0, "Lander Token"), 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Lander Token"), [other]);
}

/// A controller who cannot pay loses the spell and gets no Lander (XMage
/// `DivertDisasterTest.test_CantPay`).
#[test]
fn result_divert_disaster_counters_when_the_cost_cannot_be_paid() {
    let mut s = cohort(&["Divert Disaster", "Gray Ogre"]);
    s.set_player_mana_pool(0, "RRR");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    let spell = top_spell(&s).object;
    choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    s.set_player_mana_pool(1, "UU");
    let disaster = force_new_card_in_hand(&mut s, 1, "Divert Disaster");
    cast_card(&mut s, disaster);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
    assert_eq!(named(&s, 1, "Lander Token"), 0);
}

/// "Entered this turn" is history, not the lands still there (Phase
/// `bbfu10_entered_this_turn_snapshot.rs`).
#[test]
fn entry_bioengineered_future_counts_a_land_that_left() {
    let mut s = cohort(&["Bioengineered Future", "Forest", "Gray Ogre"]);
    let forest = enter_and_settle(&mut s, "Forest");
    tokens_cast(&mut s, "Bioengineered Future");
    settle(&mut s);
    move_and_settle(&mut s, forest, ZoneType::Graveyard);
    assert_eq!(named(&s, 0, "Forest"), 0);
    tokens_cast(&mut s, "Gray Ogre");
    settle(&mut s);
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
}

/// CR 614.12: a Worldsire returned with no abilities has no devour to offer
/// (Phase `xu_ifit_with_entry_ability_removal.rs`).
#[test]
fn rulings_xu_ifit_returned_worldsire_offers_no_devour() {
    let mut s = cohort(&["Xu-Ifit, Osteoharmonist", "Famished Worldsire", "Forest"]);
    let xu = on_board(&mut s, "Xu-Ifit, Osteoharmonist");
    clear_summoning_sickness(&mut s, xu);
    on_board(&mut s, "Forest");
    let worldsire = crate::support::inspect::library_card(&s, 0, "Famished Worldsire");
    let worldsire = move_card(&mut s, worldsire, ZoneType::Graveyard);
    activate(&mut s, xu, 0);
    assert!(s.choose_target(Target::GraveyardCard(worldsire)));
    for _ in 0..10 {
        if s.game().state.stack_objects.is_empty() {
            break;
        }
        assert!(offered_cards(&s).is_empty(), "devour was offered");
        s.step_action(0);
    }
    settle(&mut s);
    assert_eq!(named(&s, 0, "Famished Worldsire"), 0);
    assert_eq!(named(&s, 0, "Forest"), 1);
}

// A departed host: Auras whose abilities read the creature they were on.

use crate::support::{
    inspect::permanent,
    play::{bolt, tap_for_mana, target_opponent},
};

/// Cast `aura` onto `host` and resolve it, leaving its enters trigger (if it
/// has one) choosing a target or on the stack.
fn enchant(s: &mut Scenario, aura: &str, host: managym::state::game_object::PermanentId) {
    let card = force_new_card_in_hand(s, 0, aura);
    cast_card(s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(host)));
    }
    crate::support::play::resolve_top(s);
}

/// The host leaves while the Aura's ability is waiting; priority then moves the
/// orphaned Aura to the graveyard.
fn remove_in_response(s: &mut Scenario, permanent: managym::state::game_object::PermanentId) {
    let card = card_of(s, permanent);
    move_card(s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
}

/// CR 608.2h: Pain for All's creature deals the damage with its last known
/// power, lifelink and controller once it has left.
#[test]
fn pain_for_all_departed_host_still_deals_its_last_power() {
    let mut s = cohort(&["Pain for All", "Healer's Hawk"]);
    let hawk = on_board(&mut s, "Healer's Hawk");
    set_counters(&mut s, hawk, CounterKind::PlusOnePlusOne, 4);
    enchant(&mut s, "Pain for All", hawk);
    target_opponent(&mut s);
    remove_in_response(&mut s, hawk);
    settle(&mut s);
    s.assert_life(1, 15);
    s.assert_life(0, 25);
}

/// With only the Aura gone, "enchanted creature" is the one it was on.
#[test]
fn pain_for_all_departed_aura_leaves_its_creature_dealing_damage() {
    let mut s = cohort(&["Pain for All", "Healer's Hawk"]);
    let hawk = on_board(&mut s, "Healer's Hawk");
    enchant(&mut s, "Pain for All", hawk);
    target_opponent(&mut s);
    let aura = s.battlefield_permanents_named(0, "Pain for All")[0];
    remove_in_response(&mut s, aura);
    settle(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 21);
}

/// CR 400.7: a creature that leaves and returns while the reflect trigger waits
/// is a new one; the damage the old one was dealt still lands, as its damage
/// (Phase's blink scenario).
#[test]
fn pain_for_all_reflects_after_its_creature_blinks() {
    let mut s = cohort(&[
        "Pain for All",
        "Healer's Hawk",
        "Lightning Bolt",
        "Unsummon",
    ]);
    let hawk = on_board(&mut s, "Healer's Hawk");
    set_counters(&mut s, hawk, CounterKind::PlusOnePlusOne, 4);
    enchant(&mut s, "Pain for All", hawk);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 15);
    s.assert_life(0, 25);
    bolt(&mut s, hawk);
    crate::support::play::flicker_permanent(&mut s, hawk);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Healer's Hawk"), 1);
    assert_eq!(named(&s, 0, "Pain for All"), 0);
    s.assert_life(1, 12);
    s.assert_life(0, 28);
}

/// CR 608.2h: the enters trigger reads the power and lifelink the creature last
/// had, not those of the one that came back.
#[test]
fn pain_for_all_blinked_host_deals_its_last_power() {
    let mut s = cohort(&["Pain for All", "Healer's Hawk", "Unsummon"]);
    let hawk = on_board(&mut s, "Healer's Hawk");
    set_counters(&mut s, hawk, CounterKind::PlusOnePlusOne, 4);
    enchant(&mut s, "Pain for All", hawk);
    target_opponent(&mut s);
    crate::support::play::flicker_permanent(&mut s, hawk);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Healer's Hawk"), 1);
    s.assert_life(1, 15);
    s.assert_life(0, 25);
}

/// "Any other target": players and other creatures, never the host. A fork at
/// the choice resolves alike.
#[test]
fn pain_for_all_cannot_target_the_enchanted_creature() {
    let mut s = cohort(&["Pain for All", "Hill Giant", "Gray Ogre"]);
    let giant = on_board(&mut s, "Hill Giant");
    let ogre = on_board(&mut s, "Gray Ogre");
    enchant(&mut s, "Pain for All", giant);
    let offered = offered_targets(&s);
    assert!(!offered.contains(&Target::Permanent(giant)), "{offered:?}");
    assert!(offered.contains(&Target::Permanent(ogre)));
    assert!(offered.contains(&Target::Player(PlayerId(1))));
    let mut fork = s.clone();
    for s in [&mut s, &mut fork] {
        assert!(s.choose_target(Target::Permanent(ogre)));
        let ogre = card_of(s, ogre);
        settle(s);
        assert_eq!(zone_of(s, ogre), Some(ZoneType::Graveyard));
    }
}

/// The reflected damage comes from the creature that was dealt damage, even
/// when that damage killed it.
#[test]
fn pain_for_all_reflects_lethal_damage_from_the_departed_creature() {
    let mut s = cohort(&["Pain for All", "Healer's Hawk", "Lightning Bolt"]);
    let hawk = on_board(&mut s, "Healer's Hawk");
    enchant(&mut s, "Pain for All", hawk);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 21);
    bolt(&mut s, hawk);
    settle(&mut s);
    // Three reflected, with the Hawk's lifelink (the Bolt's damage has none).
    s.assert_life(1, 16);
    s.assert_life(0, 24);
}

#[test]
fn pain_for_all_twice_on_one_creature_reflects_twice() {
    let mut s = cohort(&["Pain for All", "Hill Giant", "Lightning Bolt"]);
    let giant = on_board(&mut s, "Hill Giant");
    for _ in 0..2 {
        enchant(&mut s, "Pain for All", giant);
        target_opponent(&mut s);
        settle(&mut s);
    }
    // The first enters trigger found no other Pain; each dealt three, and the
    // damaged creature was never the target.
    s.assert_life(1, 14);
    bolt(&mut s, giant);
    for _ in 0..8 {
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else {
            settle(&mut s);
        }
    }
    s.assert_life(1, 8);
}

/// CR 701.14a, 702.2: the enchanted creature fights with the Aura's +0/+2.
#[test]
fn meltstriders_resolve_fights_with_its_toughness_bonus() {
    for aura_leaves in [false, true] {
        let mut s = cohort(&["Meltstrider's Resolve", "Gray Ogre", "Hill Giant"]);
        let ogre = on_board(&mut s, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let ogre_card = card_of(&s, ogre);
        enchant(&mut s, "Meltstrider's Resolve", ogre);
        assert!(s.choose_target(Target::Permanent(giant)));
        if aura_leaves {
            let aura = s.battlefield_permanents_named(0, "Meltstrider's Resolve")[0];
            remove_in_response(&mut s, aura);
        }
        settle(&mut s);
        assert_eq!(permanent(&s, giant).damage, 2);
        // Without the Aura it is a 2/2 again, and three damage kills it.
        let expected = if aura_leaves {
            ZoneType::Graveyard
        } else {
            ZoneType::Battlefield
        };
        assert_eq!(zone_of(&s, ogre_card), Some(expected));
    }
}

/// CR 701.14b: no fight, and no damage from the departed creature.
#[test]
fn meltstriders_resolve_departed_host_fights_nothing() {
    let mut s = cohort(&["Meltstrider's Resolve", "Gray Ogre", "Hill Giant"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    enchant(&mut s, "Meltstrider's Resolve", ogre);
    assert!(s.choose_target(Target::Permanent(giant)));
    remove_in_response(&mut s, ogre);
    settle(&mut s);
    assert_eq!(permanent(&s, giant).damage, 0);
}

#[test]
fn meltstriders_resolve_needs_no_target_and_forbids_a_second_blocker() {
    let mut s = cohort(&["Meltstrider's Resolve", "Gray Ogre", "Hill Giant"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    enchant(&mut s, "Meltstrider's Resolve", ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 4));
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Hill Giant");
    }
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    assert!(
        !has_action(&s, |a| matches!(
            a,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )),
        "a second blocker is not offered"
    );
}

/// Both of Cryoshatter's events destroy the creature, which -5/-0 alone
/// never would.
#[test]
fn cryoshatter_destroys_on_damage_and_on_attacking() {
    for attack in [false, true] {
        let mut s = cohort(&[
            "Cryoshatter",
            "Hill Giant",
            "Lightning Bolt",
            "Wall of Stone",
        ]);
        let name = if attack {
            "Hill Giant"
        } else {
            "Wall of Stone"
        };
        let host = on_board(&mut s, name);
        let card = card_of(&s, host);
        clear_summoning_sickness(&mut s, host);
        enchant(&mut s, "Cryoshatter", host);
        let (power, _) = s.game().characteristics(host).pt();
        assert_eq!(power, if attack { -2 } else { -5 });
        if attack {
            pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
            attack_with(&mut s, host);
        } else {
            bolt(&mut s, host);
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{name}");
    }
}

/// Ruling: tapping it as a cost destroys it, and the ability still resolves;
/// the trigger destroys it even after Cryoshatter leaves.
#[test]
fn cryoshatter_tapped_as_a_cost_destroys_without_the_aura() {
    let mut s = cohort(&["Cryoshatter", "Llanowar Elves"]);
    let elves = on_board(&mut s, "Llanowar Elves");
    let card = card_of(&s, elves);
    clear_summoning_sickness(&mut s, elves);
    enchant(&mut s, "Cryoshatter", elves);
    s.set_player_mana_pool(0, "");
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, elves);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    let aura = s.battlefield_permanents_named(0, "Cryoshatter")[0];
    remove_in_response(&mut s, aura);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn cryoshatter_on_a_tapped_creature_does_nothing_until_it_taps_again() {
    let mut s = cohort(&["Cryoshatter", "Hill Giant"]);
    let giant = on_board(&mut s, "Hill Giant");
    s.game_mut().state.permanents[giant].as_mut().unwrap().tap();
    enchant(&mut s, "Cryoshatter", giant);
    settle(&mut s);
    assert!(tapped(&s, giant));
    assert_eq!(s.battlefield_permanents_named(0, "Hill Giant"), [giant]);
}

// Landers and landfall.

use crate::support::{game::enter_battlefield, play::cast};
use managym::state::{card::Keywords, effect::EffectDuration};

fn landers(s: &Scenario, player: usize) -> usize {
    s.battlefield_permanents_named(player, "Lander Token").len()
}

/// Put a Forest onto the battlefield and resolve whatever its entry triggers.
fn landfall(s: &mut Scenario) {
    enter_and_settle(s, "Forest");
}

#[test]
fn landers_come_from_entering_creatures_and_spells() {
    for name in [
        "Biomechan Engineer",
        "Galactic Wayfarer",
        "Glacier Godmaw",
        "Dauntless Scrapbot",
        "Sami's Curiosity",
    ] {
        let mut s = cohort(&[name]);
        if name == "Sami's Curiosity" {
            cast(&mut s, name);
            settle(&mut s);
            s.assert_life(0, 22);
        } else {
            enter_and_settle(&mut s, name);
        }
        assert_eq!((landers(&s, 0), landers(&s, 1)), (1, 0), "{name}");
    }
}

#[test]
fn beamsaw_prospector_leaves_a_lander_when_it_dies() {
    let mut s = cohort(&["Beamsaw Prospector", "Lightning Bolt"]);
    let prospector = on_board(&mut s, "Beamsaw Prospector");
    bolt(&mut s, prospector);
    settle(&mut s);
    assert_eq!(landers(&s, 0), 1);
}

#[test]
fn biomechan_engineer_draws_two_and_makes_a_robot() {
    let mut s = cohort(&["Biomechan Engineer"]);
    let engineer = on_board(&mut s, "Biomechan Engineer");
    activate(&mut s, engineer, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 1);
}

#[test]
fn dauntless_scrapbot_exiles_only_opposing_graveyards() {
    let mut s = cohort(&["Dauntless Scrapbot", "Gray Ogre"]);
    let mine = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let theirs = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    enter_and_settle(&mut s, "Dauntless Scrapbot");
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Graveyard));
    let theirs = s.game().state.zones.successor(theirs).unwrap();
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
}

/// The Lander goes to the permanent's controller, who need not own it and gets
/// it even when the permanent survives.
#[test]
fn emergency_eject_gives_the_controller_a_lander() {
    for (indestructible, stolen) in [(false, false), (true, false), (false, true)] {
        let mut s = cohort(&["Emergency Eject", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        if indestructible {
            until_end_of_turn(
                &mut s,
                ogre,
                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            );
        }
        if stolen {
            let affected = s.game().affected_permanent(ogre).unwrap();
            s.game_mut().apply_continuous(
                None,
                PlayerId(0),
                [affected],
                Modification::Control,
                EffectDuration::Indefinite,
            );
        }
        cast(&mut s, "Emergency Eject");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        let controller = usize::from(!stolen);
        assert_eq!(landers(&s, controller), 1, "{indestructible} {stolen}");
        assert_eq!(landers(&s, 1 - controller), 0);
        assert_eq!(
            s.battlefield_permanents_named(1, "Gray Ogre").len(),
            usize::from(indestructible)
        );
    }
}

/// CR 120.4a: only damage beyond lethal, counting marked damage, is excess.
#[test]
fn orbital_plunge_makes_a_lander_only_for_excess_damage() {
    for (name, counters, marked, lander) in [
        ("Hill Giant", 0, false, 1),
        ("Hill Giant", 3, false, 0),
        ("Wall of Stone", 0, false, 0),
        ("Wall of Stone", 0, true, 1),
    ] {
        let mut s = cohort(&["Orbital Plunge", "Lightning Bolt", name]);
        let creature = on_board(&mut s, name);
        if counters > 0 {
            set_counters(&mut s, creature, CounterKind::PlusOnePlusOne, counters);
        }
        if marked {
            bolt(&mut s, creature);
        }
        cast(&mut s, "Orbital Plunge");
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(&mut s);
        assert_eq!(landers(&s, 0), lander, "{name} {counters} {marked}");
    }
}

#[test]
fn seedship_impact_makes_a_lander_for_mana_value_two_or_less() {
    for (name, indestructible, lander) in [
        ("Sol Ring", false, 1),
        ("Prophetic Prism", false, 1),
        ("Chromatic Lantern", false, 0),
        ("Sol Ring", true, 1),
    ] {
        let mut s = cohort(&["Seedship Impact", name]);
        let artifact = s.force_permanent_on_battlefield(1, name);
        if indestructible {
            until_end_of_turn(
                &mut s,
                artifact,
                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            );
        }
        cast(&mut s, "Seedship Impact");
        assert!(s.choose_target(Target::Permanent(artifact)));
        settle(&mut s);
        assert_eq!(landers(&s, 0), lander, "{name}");
        assert_eq!(
            s.battlefield_permanents_named(1, name).len(),
            usize::from(indestructible)
        );
    }
}

#[test]
fn seedship_agrarian_makes_a_lander_when_tapped_and_grows_with_lands() {
    let mut s = cohort(&["Seedship Agrarian"]);
    let agrarian = on_board(&mut s, "Seedship Agrarian");
    clear_summoning_sickness(&mut s, agrarian);
    landfall(&mut s);
    assert_eq!(counters_of(&s, agrarian, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(landers(&s, 0), 0);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, agrarian);
    settle(&mut s);
    assert_eq!(landers(&s, 0), 1);
}

#[test]
fn sunstar_expansionist_needs_an_opponent_with_more_lands() {
    for opposing in [0, 1] {
        let mut s = cohort(&["Sunstar Expansionist"]);
        for _ in 0..opposing {
            s.force_permanent_on_battlefield(1, "Forest");
        }
        enter_and_settle(&mut s, "Sunstar Expansionist");
        assert_eq!(landers(&s, 0), opposing);
        let expansionist = s.battlefield_permanents_named(0, "Sunstar Expansionist")[0];
        landfall(&mut s);
        assert_eq!(s.game().characteristics(expansionist).pt(), (3, 3));
    }
}

#[test]
fn landfall_pumps_and_life_gain_read_their_own_creature() {
    let mut s = cohort(&[
        "Icecave Crasher",
        "Remnant Elemental",
        "Eumidian Terrabotanist",
    ]);
    let crasher = on_board(&mut s, "Icecave Crasher");
    let elemental = on_board(&mut s, "Remnant Elemental");
    on_board(&mut s, "Eumidian Terrabotanist");
    enter_battlefield(&mut s, "Forest");
    pass_until(&mut s, ActionSpaceKind::OrderTriggers);
    settle(&mut s);
    assert_eq!(s.game().characteristics(crasher).pt(), (5, 4));
    assert_eq!(s.game().characteristics(elemental).pt(), (2, 4));
    s.assert_life(0, 21);
}

/// The set is fixed as the ability resolves (CR 611.2c).
#[test]
fn glacier_godmaw_pumps_the_creatures_present_on_resolution() {
    let mut s = cohort(&["Glacier Godmaw", "Gray Ogre", "Hill Giant"]);
    on_board(&mut s, "Glacier Godmaw");
    let ogre = on_board(&mut s, "Gray Ogre");
    landfall(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    let later = on_board(&mut s, "Hill Giant");
    assert_eq!(s.game().characteristics(later).pt(), (3, 3));
    assert!(!keywords(&s, later).has(Keyword::Vigilance));
}

#[test]
fn genemorph_imago_sets_base_size_by_the_land_count_on_resolution() {
    for (lands, size) in [(4, 3), (5, 6)] {
        let mut s = cohort(&["Genemorph Imago", "Hill Giant"]);
        on_board(&mut s, "Genemorph Imago");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
        for index in 0..lands {
            s.force_permanent_on_battlefield(0, ["Forest", "Island"][index / 4]);
        }
        enter_battlefield(&mut s, "Plains");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert_eq!(
            s.game().characteristics(giant).pt(),
            (size + 1, size + 1),
            "{lands}"
        );
    }
}

#[test]
fn harmonious_grovestrider_counts_its_controllers_lands() {
    let mut s = cohort(&["Harmonious Grovestrider"]);
    s.force_permanent_on_battlefield(1, "Forest");
    on_board(&mut s, "Forest");
    let strider = on_board(&mut s, "Harmonious Grovestrider");
    assert_eq!(s.game().characteristics(strider).pt(), (1, 1));
    on_board(&mut s, "Island");
    assert_eq!(s.game().characteristics(strider).pt(), (2, 2));
}

#[test]
fn territorial_bruntar_grants_the_first_nonland_card_for_the_turn() {
    let mut s = cohort(&["Territorial Bruntar", "Lightning Bolt"]);
    on_board(&mut s, "Territorial Bruntar");
    let top = pin_top(&mut s, &["Island", "Swamp", "Lightning Bolt"]);
    enter_battlefield(&mut s, "Mountain");
    s.pass_priority();
    settle(&mut s);
    let exiled: Vec<_> = top
        .iter()
        .map(|card| s.game().state.zones.successor(*card).unwrap())
        .collect();
    for card in &exiled {
        assert_eq!(zone_of(&s, *card), Some(ZoneType::Exile));
    }
    assert!(castable(&mut s, exiled[2]));
    assert!(!castable(&mut s, exiled[0]));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, exiled[2]));
}

// Spells.

use crate::support::{
    inspect::{now, permanent_of},
    play::resolve_everything,
};

fn from_hand(s: &mut Scenario, name: &str) {
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
}

fn aim(s: &mut Scenario, permanent: managym::state::game_object::PermanentId) {
    assert!(s.choose_target(Target::Permanent(permanent)));
}

#[test]
fn archenemys_charm_has_three_modes() {
    let mut s = cohort(&["Archenemy's Charm", "Gray Ogre", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);
    from_hand(&mut s, "Archenemy's Charm");
    choose_mode(&mut s, 0);
    aim(&mut s, giant);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, giant_card)), Some(ZoneType::Exile));

    let ogre = on_board(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "BBB");
    from_hand(&mut s, "Archenemy's Charm");
    choose_mode(&mut s, 2);
    aim(&mut s, ogre);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
    assert!(keywords(&s, ogre).has(Keyword::Lifelink));
}

/// Returning two cards still returns one that stayed legal.
#[test]
fn archenemys_charm_returns_the_still_legal_card() {
    let mut s = cohort(&["Archenemy's Charm", "Gray Ogre", "Hill Giant"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    from_hand(&mut s, "Archenemy's Charm");
    // With nothing on the battlefield only the return mode is legal.
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ChooseMode { mode: 0 | 2, .. }
    )));
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 1);
    }
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(s.choose_target(Target::GraveyardCard(giant)));
    move_card(&mut s, ogre, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, giant)), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Exile));
}

#[test]
fn biosynthic_burst_grows_untaps_and_protects() {
    let mut s = cohort(&["Biosynthic Burst", "Gray Ogre", "Lightning Bolt"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tap();
    from_hand(&mut s, "Biosynthic Burst");
    aim(&mut s, ogre);
    settle(&mut s);
    assert!(!tapped(&s, ogre));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    for keyword in [Keyword::Reach, Keyword::Trample, Keyword::Indestructible] {
        assert!(keywords(&s, ogre).has(keyword));
    }
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), [ogre]);
}

/// A position with `lands` Forests and Consult on the stack, stopped at its
/// first look.
fn consult(lands: usize, kicked: bool) -> (Scenario, Vec<managym::state::game_object::ObjectId>) {
    let mut s = cohort(&[
        "Consult the Star Charts",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
        "Forest",
    ]);
    for _ in 0..lands {
        on_board(&mut s, "Forest");
    }
    let top = pin_top(&mut s, &["Gray Ogre", "Hill Giant", "Lightning Bolt"]);
    from_hand(&mut s, "Consult the Star Charts");
    if kicked {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    } else if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    s.pass_priority();
    s.pass_priority();
    (s, top)
}

#[test]
fn consult_the_star_charts_takes_one_or_two_kicked() {
    for kicked in [false, true] {
        let (mut s, top) = consult(3, kicked);
        let before = hand(&s, 0).len();
        let size = s.zone_size(0, ZoneType::Library);
        assert_eq!(offered_cards(&s).len(), 3, "one per land");
        select_card(&mut s, top[0]);
        if kicked {
            select_card(&mut s, top[1]);
        }
        settle(&mut s);
        let taken = if kicked { 2 } else { 1 };
        assert_eq!(hand(&s, 0).len(), before + taken);
        assert_eq!(s.zone_size(0, ZoneType::Library), size - taken);
        let knowledge = &s.game().state.players[0].known_library;
        assert!(
            knowledge.own.keys().all(|position| *position < size - 3),
            "the random bottom order is unknown: {knowledge:?}"
        );
    }
}

/// The opponent's view is the same whichever card was taken.
#[test]
fn consult_the_star_charts_keeps_the_pick_private() {
    let view = |pick: usize| {
        let (mut s, top) = consult(3, false);
        select_card(&mut s, top[pick]);
        settle(&mut s);
        let seen = Observation::for_player(s.game(), managym::state::game_object::PlayerId(1));
        format!(
            "{:?}",
            (seen.opponent, seen.opponent_cards, seen.recent_events)
        )
    };
    assert_eq!(view(0), view(2));
}

#[test]
fn consult_the_star_charts_with_few_or_no_lands() {
    let (mut s, _) = consult(0, false);
    let before = hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before);
    let (mut s, top) = consult(1, true);
    assert_eq!(offered_cards(&s), [top[0]]);
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, top[0])), Some(ZoneType::Hand));
}

#[test]
fn cut_propulsion_makes_the_target_damage_itself() {
    // A flier takes twice its power; deathtouch makes any of it lethal.
    for (name, survives) in [
        ("Hill Giant", false),
        ("Typhoid Rats", false),
        ("Wall of Stone", true),
    ] {
        let mut s = cohort(&["Cut Propulsion", name]);
        let target = s.force_permanent_on_battlefield(1, name);
        from_hand(&mut s, "Cut Propulsion");
        aim(&mut s, target);
        settle(&mut s);
        assert_eq!(
            !s.battlefield_permanents_named(1, name).is_empty(),
            survives,
            "{name}"
        );
    }
    let mut s = cohort(&["Cut Propulsion", "Healer's Hawk", "Hill Giant"]);
    let hawk = s.force_permanent_on_battlefield(1, "Healer's Hawk");
    from_hand(&mut s, "Cut Propulsion");
    aim(&mut s, hawk);
    settle(&mut s);
    s.assert_life(1, 22);
    let giant = on_board(&mut s, "Hill Giant");
    until_end_of_turn(&mut s, giant, Modification::pump(-5, 0));
    from_hand(&mut s, "Cut Propulsion");
    aim(&mut s, giant);
    settle(&mut s);
    assert_eq!(permanent(&s, giant).damage, 0);
}

#[test]
fn depressurize_destroys_only_at_zero_power_or_less() {
    for (name, survives) in [("Hill Giant", false), ("Serra Angel", true)] {
        let mut s = cohort(&["Depressurize", name]);
        let target = s.force_permanent_on_battlefield(1, name);
        from_hand(&mut s, "Depressurize");
        aim(&mut s, target);
        settle(&mut s);
        let left = s.battlefield_permanents_named(1, name);
        assert_eq!(!left.is_empty(), survives, "{name}");
        if survives {
            assert_eq!(s.game().characteristics(target).power, 1);
        }
    }
}

#[test]
fn desculpting_blast_makes_a_drone_only_for_an_attacker() {
    for attacking in [false, true] {
        let mut s = cohort(&["Desculpting Blast", "Gray Ogre"]);
        let ogre = on_board(&mut s, "Gray Ogre");
        let card = card_of(&s, ogre);
        if attacking {
            clear_summoning_sickness(&mut s, ogre);
            pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
            attack_with(&mut s, ogre);
            s.set_player_mana_pool(0, "UU");
        }
        from_hand(&mut s, "Desculpting Blast");
        aim(&mut s, ogre);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
        assert_eq!(
            s.battlefield_permanents_named(0, "Drone Token").len(),
            usize::from(attacking)
        );
    }
}

#[test]
fn devastating_onslaught_copies_x_times_until_the_end_step() {
    for (x, doubled) in [(0, false), (3, false), (2, true)] {
        let mut s = cohort(&[
            "Devastating Onslaught",
            "All-Fates Scroll",
            "Exalted Sunborn",
        ]);
        let scroll = on_board(&mut s, "All-Fates Scroll");
        if doubled {
            on_board(&mut s, "Exalted Sunborn");
        }
        from_hand(&mut s, "Devastating Onslaught");
        if x != 0 {
            choose_mode(&mut s, x);
        } else if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(&mut s, 0);
        }
        aim(&mut s, scroll);
        settle(&mut s);
        let copies = if doubled { 2 * x } else { x };
        assert_eq!(
            s.battlefield_permanents_named(0, "All-Fates Scroll").len(),
            1 + copies,
            "x={x}"
        );
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "All-Fates Scroll"),
            [scroll]
        );
    }
}

#[test]
fn diplomatic_relations_deals_the_boosted_power() {
    for gone in [None, Some(0), Some(1)] {
        let mut s = cohort(&["Diplomatic Relations", "Gray Ogre", "Hill Giant"]);
        let ogre = on_board(&mut s, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        from_hand(&mut s, "Diplomatic Relations");
        aim(&mut s, ogre);
        aim(&mut s, giant);
        if let Some(index) = gone {
            remove_in_response(&mut s, [ogre, giant][index]);
        }
        settle(&mut s);
        if gone != Some(0) {
            assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
            assert!(keywords(&s, ogre).has(Keyword::Vigilance));
        }
        // Three damage is exactly lethal; neither illegal case deals any.
        assert_eq!(
            s.battlefield_permanents_named(1, "Hill Giant").is_empty(),
            gone != Some(0),
            "{gone:?}"
        );
    }
}

#[test]
fn dual_sun_technique_draws_for_a_countered_creature() {
    for counters in [0, 1] {
        let mut s = cohort(&["Dual-Sun Technique", "Gray Ogre"]);
        let ogre = on_board(&mut s, "Gray Ogre");
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, counters);
        let before = hand(&s, 0).len();
        from_hand(&mut s, "Dual-Sun Technique");
        aim(&mut s, ogre);
        settle(&mut s);
        assert!(keywords(&s, ogre).has(Keyword::DoubleStrike));
        assert_eq!(hand(&s, 0).len(), before + counters as usize);
    }
}

/// At one life with Void on, both cards are drawn before the loss is checked.
#[test]
fn hymn_of_the_faller_draws_twice_with_void() {
    for (void, life) in [(false, 20), (true, 20), (true, 1)] {
        let mut s = cohort(&["Hymn of the Faller", "Gray Ogre"]);
        if void {
            let ogre = on_board(&mut s, "Gray Ogre");
            remove_in_response(&mut s, ogre);
        }
        s.game_mut().state.players[0].life = life;
        let size = s.zone_size(0, ZoneType::Library);
        from_hand(&mut s, "Hymn of the Faller");
        s.pass_priority();
        s.pass_priority();
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        settle(&mut s);
        // Casting took Hymn from the library into hand first.
        let drawn = size - 1 - s.zone_size(0, ZoneType::Library);
        assert_eq!(drawn, 1 + usize::from(void));
        s.assert_life(0, life - 1);
        assert_eq!(s.game().is_game_over(), life == 1);
    }
}

#[test]
fn lost_in_space_lets_the_owner_choose_and_surveils() {
    let mut s = cohort(&["Lost in Space", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = card_of(&s, giant);
    from_hand(&mut s, "Lost in Space");
    aim(&mut s, giant);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(
        s.action_space().player,
        Some(managym::state::game_object::PlayerId(1))
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Library));

    // An illegal target counters the whole spell, surveil included.
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    from_hand(&mut s, "Lost in Space");
    aim(&mut s, giant);
    remove_in_response(&mut s, giant);
    s.pass_priority();
    s.pass_priority();
    assert!(offered_cards(&s).is_empty());
    assert!(s.game().state.stack_objects.is_empty());
}

/// State-based actions wait for the surveil to finish, so the Aura is still on
/// the battlefield here; what it was attached to is not.
#[test]
fn lost_in_space_shows_no_host_for_the_aura_it_strands() {
    let mut s = cohort(&["Lost in Space", "Meltstrider's Resolve", "Hill Giant"]);
    let giant = on_board(&mut s, "Hill Giant");
    enchant(&mut s, "Meltstrider's Resolve", giant);
    settle(&mut s);
    from_hand(&mut s, "Lost in Space");
    aim(&mut s, giant);
    s.pass_priority();
    s.pass_priority();
    // The owner chooses an end of the library, then the surveil asks.
    crate::support::play::choose_mode(&mut s, 0);
    assert!(!offered_cards(&s).is_empty(), "surveilling");
    let observation = managym::agent::observation::Observation::new(s.game(), &[]);
    let permanents = [
        &observation.agent_permanents,
        &observation.opponent_permanents,
    ];
    assert!(permanents
        .iter()
        .flat_map(|side| side.iter())
        .all(|permanent| permanent.attached_to.is_none()));
}

#[test]
fn pull_through_the_weft_returns_permanents_then_lands_tapped() {
    let mut s = cohort(&[
        "Pull Through the Weft",
        "Gray Ogre",
        "Hill Giant",
        "Forest",
        "Island",
        "Eumidian Terrabotanist",
    ]);
    on_board(&mut s, "Eumidian Terrabotanist");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    let island = plant_in_graveyard(&mut s, 0, "Island");
    from_hand(&mut s, "Pull Through the Weft");
    for card in [ogre, giant, forest, island] {
        assert!(s.choose_target(Target::GraveyardCard(card)));
    }
    resolve_everything(&mut s);
    for card in [ogre, giant] {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
    }
    for card in [forest, island] {
        let land = permanent_of(&s, now(&s, card)).unwrap();
        assert!(tapped(&s, land));
    }
    s.assert_life(0, 22);
}

#[test]
fn rig_for_war_grants_power_reach_and_first_strike() {
    let mut s = cohort(&["Rig for War", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    from_hand(&mut s, "Rig for War");
    aim(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 2));
    assert!(keywords(&s, ogre).has(Keyword::Reach));
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
}

#[test]
fn ruinous_rampage_burns_opponents_or_exiles_small_artifacts() {
    let mut s = cohort(&["Ruinous Rampage", "All-Fates Scroll", "Darksteel Colossus"]);
    let scroll = on_board(&mut s, "All-Fates Scroll");
    let scroll = card_of(&s, scroll);
    let colossus = on_board(&mut s, "Darksteel Colossus");
    from_hand(&mut s, "Ruinous Rampage");
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(1, 17);
    s.assert_life(0, 20);
    from_hand(&mut s, "Ruinous Rampage");
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, scroll)), Some(ZoneType::Exile));
    assert_eq!(
        s.battlefield_permanents_named(0, "Darksteel Colossus"),
        [colossus]
    );
}

#[test]
fn space_time_anomaly_mills_your_life_total() {
    for (life, target) in [(7, 1), (7, 0), (500, 1)] {
        let mut s = cohort(&["Space-Time Anomaly"]);
        s.game_mut().state.players[0].life = life;
        from_hand(&mut s, "Space-Time Anomaly");
        assert!(
            s.choose_target(Target::Player(managym::state::game_object::PlayerId(
                target
            )))
        );
        let size = s.zone_size(target, ZoneType::Library);
        s.pass_priority();
        s.pass_priority();
        let milled = size - s.zone_size(target, ZoneType::Library);
        assert_eq!(milled, size.min(life as usize));
    }
}

/// Only the creatures present on resolution are pumped, and they untap only
/// on an opponent's turn.
#[test]
fn zealous_display_untaps_on_the_opponents_turn() {
    for opponents_turn in [false, true] {
        let mut s = cohort(&["Zealous Display", "Gray Ogre", "Hill Giant"]);
        let ogre = on_board(&mut s, "Gray Ogre");
        if opponents_turn {
            s.advance_to_active_step(1, StepKind::Main);
            s.pass_priority();
        }
        s.game_mut().state.permanents[ogre].as_mut().unwrap().tap();
        s.set_player_mana_pool(0, "WWW");
        from_hand(&mut s, "Zealous Display");
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (4, 2));
        assert_eq!(tapped(&s, ogre), !opponents_turn);
        let later = on_board(&mut s, "Hill Giant");
        assert_eq!(s.game().characteristics(later).pt(), (3, 3));
    }
}

// Equipment, Void, tapping and the end step.

use crate::support::{game::plant_in_graveyard as in_graveyard, inspect::library};
use managym::agent::action::ActionSpaceKind as Space;

type Id = managym::state::game_object::PermanentId;

fn pt(s: &Scenario, id: Id) -> (i32, i32) {
    s.game().characteristics(id).pt()
}

/// Something nonland leaves the battlefield, which turns Void on.
fn void_on(s: &mut Scenario) {
    let spare = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spare = card_of(s, spare);
    move_card(s, spare, ZoneType::Graveyard);
}

fn end_step(s: &mut Scenario) {
    s.advance_to_step(StepKind::End);
    settle(s);
}

#[test]
fn etb_equipment_attaches_and_grants() {
    for (name, size, keyword, lasts) in [
        ("Illvoi Light Jammer", (3, 4), Keyword::Hexproof, false),
        ("Squire's Lightblade", (3, 2), Keyword::FirstStrike, false),
        ("Meltstrider's Gear", (4, 3), Keyword::Reach, true),
    ] {
        let mut s = cohort(&[name, "Gray Ogre"]);
        let ogre = on_board(&mut s, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        enter_until_target(&mut s, name);
        assert!(!offered_targets(&s).contains(&Target::Permanent(theirs)));
        assert!(s.choose_target(Target::Permanent(ogre)), "{name}");
        settle(&mut s);
        let gear = s.battlefield_permanents_named(0, name)[0];
        assert_eq!(attached_host(&s, gear), Some(ogre), "{name}");
        assert_eq!(pt(&s, ogre), size, "{name}");
        assert!(keywords(&s, ogre).has(keyword), "{name}");
        s.advance_to_active_step(1, StepKind::Main);
        assert_eq!(keywords(&s, ogre).has(keyword), lasts, "{name}");
    }
}

fn attached_host(s: &Scenario, equipment: Id) -> Option<Id> {
    match permanent(s, equipment).attached_to? {
        managym::state::game_object::AttachmentTarget::Permanent(host) => {
            s.game().state.permanent_of(host)
        }
        managym::state::game_object::AttachmentTarget::Player(_) => None,
    }
}

/// The target needs no equipped relation, and "up to one" may be none.
#[test]
fn atomic_microsizer_shrinks_any_creature() {
    let mut s = cohort(&["Atomic Microsizer", "Gray Ogre", "Hill Giant"]);
    let sizer = on_board(&mut s, "Atomic Microsizer");
    let ogre = on_board(&mut s, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    activate(&mut s, sizer, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (3, 2));
    attack(&mut s, ogre);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(pt(&s, giant), (3, 3), "base 1/1 under two counters");
    pass_until(&mut s, Space::Priority);
    s.advance_to_step(StepKind::CombatDamage);
    s.assert_life(1, 17);
}

#[test]
fn hylderblade_moves_only_with_void() {
    for void in [false, true] {
        let mut s = cohort(&["Hylderblade", "Gray Ogre"]);
        let blade = on_board(&mut s, "Hylderblade");
        let ogre = on_board(&mut s, "Gray Ogre");
        if void {
            void_on(&mut s);
        }
        s.advance_to_step(StepKind::End);
        if void {
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        settle(&mut s);
        assert_eq!(attached_host(&s, blade), void.then_some(ogre));
        assert_eq!(pt(&s, ogre), if void { (5, 3) } else { (2, 2) });
    }
}

#[test]
fn interceptor_mechan_returns_a_card_and_grows_with_void() {
    for void in [false, true] {
        let mut s = cohort(&["Interceptor Mechan", "Kavaron Skywarden", "Gray Ogre"]);
        let warden = on_board(&mut s, "Kavaron Skywarden");
        let ogre = in_graveyard(&mut s, 0, "Gray Ogre");
        enter_until_target(&mut s, "Interceptor Mechan");
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
        settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
        if void {
            void_on(&mut s);
        }
        end_step(&mut s);
        let mechan = s.battlefield_permanents_named(0, "Interceptor Mechan")[0];
        for id in [mechan, warden] {
            assert_eq!(
                counters_of(&s, id, CounterKind::PlusOnePlusOne),
                i32::from(void)
            );
        }
    }
}

/// Once for the whole batch of combat damage; noncombat damage is nothing.
#[test]
fn elegy_acolyte_draws_once_per_combat_and_makes_a_robot_with_void() {
    let mut s = cohort(&["Elegy Acolyte", "Gray Ogre", "Hill Giant"]);
    let acolyte = on_board(&mut s, "Elegy Acolyte");
    let ogre = on_board(&mut s, "Gray Ogre");
    let cards = hand(&s, 0).len();
    for id in [acolyte, ogre] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[acolyte, ogre]);
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    s.assert_life(0, 23); // 4 lifelink, then lose 1
    void_on(&mut s);
    end_step(&mut s);
    assert_eq!(named(&s, 0, "Robot Token"), 1);
}

#[test]
fn chrome_companion_gains_life_and_tucks_a_card() {
    let mut s = cohort(&["Chrome Companion", "Gray Ogre"]);
    let dog = on_board(&mut s, "Chrome Companion");
    clear_summoning_sickness(&mut s, dog);
    let ogre = in_graveyard(&mut s, 1, "Gray Ogre");
    activate(&mut s, dog, 0);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    s.assert_life(0, 21);
    assert_eq!(library(&s, 1).first().copied(), Some(now(&s, ogre)));
}

/// "Another" creature, and a bonus never goes below zero (CR 107.1b).
#[test]
fn hemosymbic_mite_pumps_by_its_power() {
    for counters in [-2, 0, 2] {
        let mut s = cohort(&["Hemosymbic Mite", "Gray Ogre"]);
        let mite = on_board(&mut s, "Hemosymbic Mite");
        let ogre = on_board(&mut s, "Gray Ogre");
        let (kind, amount) = if counters < 0 {
            until_end_of_turn(&mut s, mite, Modification::pump(counters, 0));
            (CounterKind::PlusOnePlusOne, 0)
        } else {
            (CounterKind::PlusOnePlusOne, counters)
        };
        set_counters(&mut s, mite, kind, amount);
        attack(&mut s, mite);
        assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        let bonus = (1 + counters).max(0);
        assert_eq!(pt(&s, ogre), (2 + bonus, 2 + bonus), "{counters}");
    }
}

/// Declining the sacrifice gets nothing.
#[test]
fn comet_crawler_and_swarm_culler_pay_off_only_when_sacrificing() {
    for name in ["Comet Crawler", "Swarm Culler"] {
        for sacrifice in [false, true] {
            let mut s = cohort(&[name, "Gray Ogre"]);
            let source = on_board(&mut s, name);
            let ogre = on_board(&mut s, "Gray Ogre");
            let fodder = card_of(&s, ogre);
            let cards = hand(&s, 0).len();
            let before = pt(&s, source);
            clear_summoning_sickness(&mut s, source);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with_group(&mut s, &[source]);
            s.pass_priority();
            s.pass_priority();
            if sacrifice {
                select_card(&mut s, fodder);
            } else {
                choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            }
            settle(&mut s);
            assert_eq!(named(&s, 0, "Gray Ogre"), usize::from(!sacrifice), "{name}");
            let culler = name == "Swarm Culler";
            assert_eq!(
                hand(&s, 0).len(),
                cards + usize::from(culler && sacrifice),
                "{name}"
            );
            let bonus = if !culler && sacrifice { 2 } else { 0 };
            assert_eq!(pt(&s, source), (before.0 + bonus, before.1), "{name}");
        }
    }
}

/// The sacrifice is a cost, repeatable, and never the Zealot itself.
#[test]
fn umbral_collar_zealot_sacrifices_to_surveil() {
    let mut s = cohort(&["Umbral Collar Zealot", "Gray Ogre", "Sol Ring"]);
    let zealot = on_board(&mut s, "Umbral Collar Zealot");
    assert!(!offers_ability(&mut s, zealot, 0));
    for (fodder, mill) in [("Gray Ogre", true), ("Sol Ring", false)] {
        let id = on_board(&mut s, fodder);
        let top = pin_top(&mut s, &["Sol Ring"])[0];
        activate(&mut s, zealot, 0);
        if s.action_space().kind != Space::Priority {
            let card = card_of(&s, id);
            select_card(&mut s, card);
        }
        assert_eq!(named(&s, 0, fodder), 0, "paid before surveil");
        s.pass_priority();
        s.pass_priority();
        if mill {
            select_card(&mut s, top);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let zone = if mill {
            ZoneType::Graveyard
        } else {
            ZoneType::Library
        };
        assert_eq!(zone_of(&s, now(&s, top)), Some(zone));
    }
}

/// Two tapped creatures at both times; an empty hand still draws two.
#[test]
fn sami_and_vaultguard_need_two_tapped_creatures() {
    for tapped_creatures in [1, 2] {
        for empty_hand in [false, true] {
            let mut s = cohort(&["Sami, Ship's Engineer", "Vaultguard Trooper", "Gray Ogre"]);
            on_board(&mut s, "Sami, Ship's Engineer");
            on_board(&mut s, "Vaultguard Trooper");
            for _ in 0..tapped_creatures {
                let ogre = on_board(&mut s, "Gray Ogre");
                s.game_mut().state.permanents[ogre].as_mut().unwrap().tap();
            }
            if empty_hand {
                clear_hand(&mut s, 0);
            } else {
                force_new_card_in_hand(&mut s, 0, "Gray Ogre");
            }
            let cards = hand(&s, 0).len();
            s.advance_to_step(StepKind::End);
            if tapped_creatures < 2 {
                assert!(s.game().state.stack_objects.is_empty());
                continue;
            }
            for _ in 0..8 {
                match s.action_space().kind {
                    Space::OrderTriggers => s.step_action(0),
                    Space::Priority if !s.game().state.stack_objects.is_empty() => {
                        s.pass_priority()
                    }
                    Space::Priority => break,
                    _ => choose(&mut s, |a| matches!(a, Action::PayCost { .. })),
                }
            }
            assert_eq!(hand(&s, 0).len(), 2, "had {cards}");
            assert_eq!(named(&s, 0, "Robot Token"), 1);
            let robot = s.battlefield_permanents_named(0, "Robot Token")[0];
            assert!(tapped(&s, robot));
        }
    }
}

/// CR 608.2h: a departed Mite pumps by its last known power.
#[test]
fn hemosymbic_mite_gone_uses_its_last_power() {
    let mut s = cohort(&["Hemosymbic Mite", "Gray Ogre"]);
    let mite = on_board(&mut s, "Hemosymbic Mite");
    let ogre = on_board(&mut s, "Gray Ogre");
    set_counters(&mut s, mite, CounterKind::PlusOnePlusOne, 3);
    attack(&mut s, mite);
    assert!(s.choose_target(Target::Permanent(ogre)));
    remove_in_response(&mut s, mite);
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (6, 6));
}

#[test]
fn atomic_microsizer_target_cannot_be_blocked() {
    let mut s = cohort(&["Atomic Microsizer", "Gray Ogre"]);
    let sizer = on_board(&mut s, "Atomic Microsizer");
    let ogre = on_board(&mut s, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    activate(&mut s, sizer, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    attack(&mut s, ogre);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    for _ in 0..4 {
        assert!(!has_action(&s, |a| matches!(
            a,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )));
        if s.action_space().kind != Space::Priority {
            break;
        }
        s.pass_priority();
    }
    s.advance_to_step(StepKind::CombatDamage);
    s.assert_life(1, 18);
}

/// "If you do": declining keeps the hand. The condition is checked again on
/// resolution, and an untapped creature by then stops both abilities.
#[test]
fn vaultguard_trooper_declines_and_rechecks_on_resolution() {
    for untap in [false, true] {
        let mut s = cohort(&["Vaultguard Trooper", "Gray Ogre"]);
        on_board(&mut s, "Vaultguard Trooper");
        let ogres: Vec<_> = (0..2).map(|_| on_board(&mut s, "Gray Ogre")).collect();
        for &ogre in &ogres {
            s.game_mut().state.permanents[ogre].as_mut().unwrap().tap();
        }
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let cards = hand(&s, 0).len();
        s.advance_to_step(StepKind::End);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        if untap {
            s.game_mut().state.permanents[ogres[0]]
                .as_mut()
                .unwrap()
                .tapped = false;
        }
        s.pass_priority();
        s.pass_priority();
        if !untap {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), cards);
        assert!(s.game().state.stack_objects.is_empty());
    }
}

// The remaining creatures and artifacts.

use crate::support::inspect::library_card;

fn entered(s: &Scenario, id: managym::state::game_object::ObjectId) -> Id {
    s.game().state.permanent_of(now(s, id)).unwrap()
}

fn plus_ones(s: &Scenario, id: Id) -> i32 {
    counters_of(s, id, CounterKind::PlusOnePlusOne)
}

#[test]
fn nebula_dragon_blooming_stinger_and_molecular_modifier_pick_a_target() {
    let mut s = cohort(&["Nebula Dragon", "Blooming Stinger", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    enter_until_target(&mut s, "Nebula Dragon");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, 17);
    let stinger = enter_until_target(&mut s, "Blooming Stinger");
    let itself = entered(&s, stinger);
    assert!(!offered_targets(&s).contains(&Target::Permanent(itself)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ogre).has(Keyword::Deathtouch));

    let mut s = cohort(&["Molecular Modifier", "Gray Ogre"]);
    on_board(&mut s, "Molecular Modifier");
    let ogre = on_board(&mut s, "Gray Ogre");
    pass_until(&mut s, Space::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (3, 2));
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
}

#[test]
fn thawbringer_surveils_entering_and_dying() {
    let mut s = cohort(&["Thawbringer", "Sol Ring"]);
    let bringer = enter_and_surveil(&mut s, "Thawbringer");
    let card = card_of(&s, bringer);
    let top = pin_top(&mut s, &["Sol Ring"])[0];
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    pass_until_cards(&mut s);
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, top)), Some(ZoneType::Graveyard));
}

fn pass_until_cards(s: &mut Scenario) {
    for _ in 0..4 {
        if !offered_cards(s).is_empty() {
            return;
        }
        s.pass_priority();
    }
    panic!("no card choice");
}

fn enter_and_surveil(s: &mut Scenario, name: &str) -> Id {
    let top = pin_top(s, &["Sol Ring"])[0];
    let card = library_card(s, 0, name);
    move_card(s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until_cards(s);
    select_card(s, top);
    settle(s);
    assert_eq!(zone_of(s, now(s, top)), Some(ZoneType::Graveyard));
    entered(s, card)
}

#[test]
fn honored_knight_captain_fetches_an_equipment() {
    let mut s = cohort(&["Honored Knight-Captain", "Hylderblade"]);
    let id = enter_and_settle(&mut s, "Honored Knight-Captain");
    let captain = entered(&s, id);
    assert_eq!(named(&s, 0, "Human Soldier Token"), 1);
    let blade = library_card(&s, 0, "Hylderblade");
    s.set_player_mana_pool(0, "WWWWWW");
    activate(&mut s, captain, 0);
    pass_until_cards(&mut s);
    select_card(&mut s, blade);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Hylderblade"), 1);
    assert_eq!(named(&s, 0, "Honored Knight-Captain"), 0);
}

/// "If you do": no card discarded, nothing drawn.
#[test]
fn melded_moxite_loots_and_becomes_a_robot() {
    for accept in [false, true] {
        let mut s = cohort(&["Melded Moxite", "Gray Ogre"]);
        clear_hand(&mut s, 0);
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let card = library_card(&s, 0, "Melded Moxite");
        move_card(&mut s, card, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        s.pass_priority();
        s.pass_priority();
        if accept {
            let fodder = hand(&s, 0)[0];
            select_card(&mut s, fodder);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), if accept { 2 } else { 1 });
        let moxite = entered(&s, card);
        s.set_player_mana_pool(0, "RRR");
        activate(&mut s, moxite, 0);
        settle(&mut s);
        let robot = s.battlefield_permanents_named(0, "Robot Token")[0];
        assert!(tapped(&s, robot));
        assert_eq!(named(&s, 0, "Melded Moxite"), 0);
    }
}

/// Entering and every exit draw; the sacrifice needs no target.
#[test]
fn cryogen_relic_draws_both_ways_and_stuns() {
    for stun in [false, true] {
        let mut s = cohort(&["Cryogen Relic", "Gray Ogre"]);
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        if stun {
            s.game_mut().state.permanents[theirs]
                .as_mut()
                .unwrap()
                .tap();
        }
        let cards = hand(&s, 0).len();
        let id = enter_and_settle(&mut s, "Cryogen Relic");
        assert_eq!(hand(&s, 0).len(), cards + 1);
        let relic = entered(&s, id);
        s.set_player_mana_pool(0, "UU");
        activate(&mut s, relic, 0);
        if stun {
            assert!(s.choose_target(Target::Permanent(theirs)));
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), cards + 2);
        assert_eq!(counters_of(&s, theirs, CounterKind::Stun), i32::from(stun));
    }
}

/// Two artifacts are a legal "two cards"; one artifact covers both.
#[test]
fn alpharael_discards_an_artifact_or_two_cards() {
    for artifact in [false, true] {
        let mut s = cohort(&["Alpharael, Dreaming Acolyte", "Sol Ring", "Gray Ogre"]);
        clear_hand(&mut s, 0);
        let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        pin_top(&mut s, &["Gray Ogre", "Gray Ogre"]);
        let card = library_card(&s, 0, "Alpharael, Dreaming Acolyte");
        move_card(&mut s, card, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        s.pass_priority();
        s.pass_priority();
        if artifact {
            select_card(&mut s, ring);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), if artifact { 3 } else { 2 });
        let alpharael = entered(&s, card);
        assert!(keywords(&s, alpharael).has(Keyword::Deathtouch));
        s.advance_to_active_step(1, StepKind::Main);
        assert!(!keywords(&s, alpharael).has(Keyword::Deathtouch));
    }
}

#[test]
fn syr_vondam_pumps_the_others_on_entry_and_attack() {
    let mut s = cohort(&["Syr Vondam, the Lucent", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    let id = enter_and_settle(&mut s, "Syr Vondam, the Lucent");
    let syr = entered(&s, id);
    assert_eq!((pt(&s, ogre), pt(&s, syr)), ((3, 2), (4, 4)));
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(pt(&s, ogre), (2, 2));
    attack(&mut s, syr);
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (3, 2));
}

#[test]
fn tenderfoot_turbodrone_mechan_and_scrapper_activate() {
    let mut s = cohort(&[
        "Intrepid Tenderfoot",
        "Kavaron Turbodrone",
        "Zookeeper Mechan",
        "Slagdrill Scrapper",
        "Sol Ring",
    ]);
    let foot = on_board(&mut s, "Intrepid Tenderfoot");
    let drone = on_board(&mut s, "Kavaron Turbodrone");
    let mechan = on_board(&mut s, "Zookeeper Mechan");
    let scrapper = on_board(&mut s, "Slagdrill Scrapper");
    for id in [drone, mechan, scrapper] {
        clear_summoning_sickness(&mut s, id);
    }
    s.set_player_mana_pool(0, "GGG");
    activate(&mut s, foot, 0);
    settle(&mut s);
    assert_eq!(plus_ones(&s, foot), 1);
    activate(&mut s, drone, 0);
    assert!(s.choose_target(Target::Permanent(foot)));
    settle(&mut s);
    assert_eq!(pt(&s, foot), (4, 4));
    assert!(keywords(&s, foot).has(Keyword::Haste));
    s.set_player_mana_pool(0, "RRRRRRR");
    activate(&mut s, mechan, 1);
    assert!(s.choose_target(Target::Permanent(foot)));
    settle(&mut s);
    assert_eq!(pt(&s, foot), (8, 4));
    let ring = on_board(&mut s, "Sol Ring");
    let cards = hand(&s, 0).len();
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, scrapper, 0);
    if s.action_space().kind != Space::Priority {
        let ring = card_of(&s, ring);
        select_card(&mut s, ring);
    }
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "GGG");
    assert!(!offers_ability(&mut s, foot, 0), "sorcery timing");
}

/// X is read once, so the Ouroboroid's own counter feeds nothing this time.
#[test]
fn ouroboroid_counts_its_power_once() {
    let mut s = cohort(&["Ouroboroid", "Gray Ogre"]);
    let boa = on_board(&mut s, "Ouroboroid");
    let ogre = on_board(&mut s, "Gray Ogre");
    pass_until(&mut s, Space::Priority);
    s.advance_to_step(StepKind::DeclareAttackers);
    assert_eq!((plus_ones(&s, boa), plus_ones(&s, ogre)), (1, 1));
}

/// CR 608.2h and 107.1b: gone, it uses its last power; negative adds nothing.
#[test]
fn ouroboroid_gone_or_shrunk() {
    for power in [3, -1] {
        let mut s = cohort(&["Ouroboroid", "Gray Ogre"]);
        let boa = on_board(&mut s, "Ouroboroid");
        let ogre = on_board(&mut s, "Gray Ogre");
        until_end_of_turn(&mut s, boa, Modification::pump(power - 1, 0));
        s.advance_to_step(StepKind::BeginningOfCombat);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        if power > 0 {
            remove_in_response(&mut s, boa);
        }
        settle(&mut s);
        assert_eq!(plus_ones(&s, ogre), power.max(0));
    }
}

#[test]
fn skystinger_grows_only_against_a_flier() {
    for (attacker, power) in [("Wind Drake", 8), ("Gray Ogre", 3)] {
        let mut s = cohort(&["Skystinger", "Wind Drake", "Gray Ogre"]);
        let stinger = s.force_permanent_on_battlefield(1, "Skystinger");
        let attacking = on_board(&mut s, attacker);
        attack(&mut s, attacking);
        pass_until(&mut s, Space::DeclareBlocker);
        while s.action_space().kind == Space::DeclareBlocker {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == stinger),
            );
        }
        s.pass_priority();
        s.pass_priority();
        assert_eq!(pt(&s, stinger), (power, 3), "{attacker}");
    }
}

#[test]
fn sunset_saboteur_must_grow_an_opposing_creature() {
    let mut s = cohort(&["Sunset Saboteur", "Gray Ogre"]);
    let saboteur = on_board(&mut s, "Sunset Saboteur");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    attack(&mut s, saboteur);
    if s.action_space().kind == Space::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(theirs)));
    }
    s.pass_priority();
    s.pass_priority();
    assert_eq!(plus_ones(&s, theirs), 1);
}

/// The counter comes from the attack, and a batch of two draws one card.
#[test]
fn haliya_draws_once_for_the_countered_attackers() {
    let mut s = cohort(&["Haliya, Ascendant Cadet", "Gray Ogre"]);
    let haliya = on_board(&mut s, "Haliya, Ascendant Cadet");
    let ogre = on_board(&mut s, "Gray Ogre");
    set_counters(&mut s, haliya, CounterKind::PlusOnePlusOne, 1);
    for id in [haliya, ogre] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[haliya, ogre]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(plus_ones(&s, ogre), 1);
    let cards = hand(&s, 0).len();
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    s.assert_life(1, 13);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

/// "With a +1/+1 counter" is read as it dealt damage, though it died there.
#[test]
fn haliya_sees_a_trampler_that_dies() {
    let mut s = cohort(&["Haliya, Ascendant Cadet", "War Mammoth", "Hill Giant"]);
    on_board(&mut s, "Haliya, Ascendant Cadet");
    let maw = on_board(&mut s, "War Mammoth");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, maw, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().state.permanents[maw].as_mut().unwrap().damage = 1;
    let cards = hand(&s, 0).len();
    attack(&mut s, maw);
    pass_until(&mut s, Space::DeclareBlocker);
    while s.action_space().kind == Space::DeclareBlocker {
        choose(
            &mut s,
            |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == giant),
        );
    }
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    assert!(s.life(1) < 20, "trample");
    assert_eq!(named(&s, 0, "War Mammoth"), 0);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

/// It counts its own death and every one beside it.
#[test]
fn meltstrider_eulogist_sees_simultaneous_deaths() {
    let mut s = cohort(&["Meltstrider Eulogist", "Gray Ogre", "Day of Judgment"]);
    let eulogist = on_board(&mut s, "Meltstrider Eulogist");
    let ogres: Vec<_> = (0..2).map(|_| on_board(&mut s, "Gray Ogre")).collect();
    for id in [eulogist, ogres[0]] {
        set_counters(&mut s, id, CounterKind::PlusOnePlusOne, 1);
    }
    let wrath = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    let cards = hand(&s, 0).len() - 1;
    cast_card(&mut s, wrath);
    for _ in 0..4 {
        settle(&mut s);
    }
    assert_eq!(hand(&s, 0).len(), cards + 2);
}

/// The Scrapper is an artifact, but not "another" one.
#[test]
fn slagdrill_scrapper_cannot_sacrifice_itself() {
    let mut s = cohort(&["Slagdrill Scrapper", "Sol Ring"]);
    let scrapper = on_board(&mut s, "Slagdrill Scrapper");
    clear_summoning_sickness(&mut s, scrapper);
    s.set_player_mana_pool(0, "CC");
    assert!(!offers_ability(&mut s, scrapper, 0));
    on_board(&mut s, "Sol Ring");
    assert!(offers_ability(&mut s, scrapper, 0));
}

#[test]
fn haliya_counters_a_creature_on_entry() {
    let mut s = cohort(&["Haliya, Ascendant Cadet", "Gray Ogre"]);
    let ogre = on_board(&mut s, "Gray Ogre");
    enter_until_target(&mut s, "Haliya, Ascendant Cadet");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(plus_ones(&s, ogre), 1);
}

// Oracle rulings for the last 69 cards.

/// An illegal target stops the whole spell, so no Lander either.
#[test]
fn rulings_an_illegal_target_makes_no_lander() {
    for name in ["Emergency Eject", "Orbital Plunge"] {
        let mut s = cohort(&[name, "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        from_hand(&mut s, name);
        aim(&mut s, giant);
        remove_in_response(&mut s, giant);
        settle(&mut s);
        assert_eq!((landers(&s, 0), landers(&s, 1)), (0, 0), "{name}");
    }
}

/// Setting base size overwrites an earlier setter, not modifiers or counters.
#[test]
fn rulings_base_size_setters_keep_modifiers_and_counters() {
    for name in ["Genemorph Imago", "Atomic Microsizer"] {
        let mut s = cohort(&[name, "Hill Giant", "Gray Ogre"]);
        let source = on_board(&mut s, name);
        let giant = on_board(&mut s, "Hill Giant");
        until_end_of_turn(
            &mut s,
            giant,
            Modification::SetBasePt {
                power: Some(7.into()),
                toughness: Some(7.into()),
            },
        );
        until_end_of_turn(&mut s, giant, Modification::pump(2, 1));
        set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
        assert_eq!(pt(&s, giant), (10, 9));
        let base = if name == "Genemorph Imago" {
            enter_battlefield(&mut s, "Forest");
            pass_until(&mut s, Space::ChooseTarget);
            3
        } else {
            let ogre = on_board(&mut s, "Gray Ogre");
            activate(&mut s, source, 0);
            assert!(s.choose_target(Target::Permanent(ogre)));
            settle(&mut s);
            attack(&mut s, ogre);
            1
        };
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert_eq!(pt(&s, giant), (base + 3, base + 2), "{name}");
    }
}

/// X is the land count as the spell resolves, not as it was cast.
#[test]
fn rulings_consult_the_star_charts_counts_lands_as_it_resolves() {
    let mut s = cohort(&["Consult the Star Charts", "Forest"]);
    on_board(&mut s, "Forest");
    from_hand(&mut s, "Consult the Star Charts");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    on_board(&mut s, "Forest");
    on_board(&mut s, "Forest");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(offered_cards(&s).len(), 3);
}

/// CR 702.19b: lethal damage is by toughness, less damage already marked.
#[test]
fn rulings_cryoshatter_blocker_still_needs_its_toughness_from_a_trampler() {
    for marked in [0, 1] {
        let mut s = cohort(&["Cryoshatter", "War Mammoth", "Gray Ogre"]);
        let mammoth = on_board(&mut s, "War Mammoth");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        enchant(&mut s, "Cryoshatter", ogre);
        s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = marked;
        attack(&mut s, mammoth);
        pass_until(&mut s, Space::DeclareBlocker);
        while s.action_space().kind == Space::DeclareBlocker {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == ogre),
            );
        }
        s.advance_to_step(StepKind::CombatDamage);
        settle(&mut s);
        s.assert_life(1, 19 - marked);
    }
}

/// Tapped as a cost, the destroy trigger sits above the ability and resolves
/// first; the ability still resolves.
#[test]
fn rulings_cryoshatter_resolves_before_the_ability_that_tapped() {
    let mut s = cohort(&["Cryoshatter", "Humble Defector"]);
    let defector = on_board(&mut s, "Humble Defector");
    let card = card_of(&s, defector);
    clear_summoning_sickness(&mut s, defector);
    enchant(&mut s, "Cryoshatter", defector);
    let cards = hand(&s, 0).len();
    activate(&mut s, defector, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), cards);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 2);
}

/// CR 707.2: the tokens take copiable values, and enter like any permanent.
#[test]
fn rulings_onslaught_copies_only_what_is_printed() {
    let onslaught = |s: &mut Scenario, target: PermanentId| {
        s.set_player_mana_pool(0, "RRRR");
        from_hand(s, "Devastating Onslaught");
        choose_mode(s, 1);
        aim(s, target);
        settle(s);
    };
    // Tapped state and counters are not copied.
    let mut s = cohort(&["Devastating Onslaught", "Sol Ring"]);
    let ring = on_board(&mut s, "Sol Ring");
    set_counters(&mut s, ring, CounterKind::Charge, 3);
    s.game_mut().state.permanents[ring].as_mut().unwrap().tap();
    onslaught(&mut s, ring);
    let token = rulings_other(&s, "Sol Ring", ring);
    assert!(!tapped(&s, token));
    assert_eq!(counters_of(&s, token, CounterKind::Charge), 0);

    // A token: what its creating effect stated.
    let mut s = cohort(&["Devastating Onslaught", "Biomechan Engineer"]);
    enter_and_settle(&mut s, "Biomechan Engineer");
    let engineer = s.battlefield_permanents_named(0, "Biomechan Engineer")[0];
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    activate(&mut s, engineer, 0);
    settle(&mut s);
    let robot = s.battlefield_permanents_named(0, "Robot Token")[0];
    set_counters(&mut s, robot, CounterKind::PlusOnePlusOne, 2);
    onslaught(&mut s, robot);
    assert_eq!(pt(&s, rulings_other(&s, "Robot Token", robot)), (2, 2));

    // A copy of something else: what it copied.
    let mut s = cohort(&["Devastating Onslaught", "Sol Ring", "Copy Artifact"]);
    let theirs = s.force_permanent_on_battlefield(1, "Sol Ring");
    let card = force_new_card_in_hand(&mut s, 0, "Copy Artifact");
    cast_card(&mut s, card);
    s.pass_priority();
    s.pass_priority();
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    let copy = s.battlefield_permanents_named(0, "Sol Ring")[0];
    onslaught(&mut s, copy);
    assert_eq!(named(&s, 0, "Sol Ring"), 2);

    // Enters abilities and "enters with" both work for the token.
    let mut s = cohort(&["Devastating Onslaught", "Cryogen Relic"]);
    let relic = on_board(&mut s, "Cryogen Relic");
    let cards = hand(&s, 0).len();
    onslaught(&mut s, relic);
    assert_eq!(hand(&s, 0).len(), cards + 1);

    let mut s = cohort(&["Devastating Onslaught", "Dockworker Drone"]);
    let drone = on_board(&mut s, "Dockworker Drone");
    onslaught(&mut s, drone);
    let token = rulings_other(&s, "Dockworker Drone", drone);
    assert_eq!(counters_of(&s, token, CounterKind::PlusOnePlusOne), 1);
}

/// Two blockers deal damage at once: one trigger for the total.
#[test]
fn rulings_pain_for_all_triggers_once_for_a_double_block() {
    let mut s = cohort(&["Pain for All", "Craw Wurm", "Gray Ogre"]);
    let wurm = on_board(&mut s, "Craw Wurm");
    enchant(&mut s, "Pain for All", wurm);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 14);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    attack(&mut s, wurm);
    pass_until(&mut s, Space::DeclareBlocker);
    while s.action_space().kind == Space::DeclareBlocker {
        choose(&mut s, |a| {
            matches!(
                a,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        });
    }
    // Priority again, then through whatever damage assignment asks.
    for _ in 0..12 {
        if !s.game().state.stack_objects.is_empty() {
            break;
        }
        s.step_action(0);
    }
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    s.assert_life(1, 10);
}

/// CR 604.3: the size is defined in the hand and graveyard too.
#[test]
fn rulings_grovestrider_counts_lands_in_every_zone() {
    let mut s = cohort(&["Harmonious Grovestrider"]);
    let in_hand = force_new_card_in_hand(&mut s, 0, "Harmonious Grovestrider");
    let in_graveyard = in_graveyard(&mut s, 0, "Harmonious Grovestrider");
    on_board(&mut s, "Forest");
    on_board(&mut s, "Island");
    assert_eq!(s.game().object_pt(in_hand), (2, 2));
    assert_eq!(s.game().object_pt(in_graveyard), (2, 2));
}

#[test]
fn rulings_hemosymbic_mite_bonus_is_fixed_on_resolution() {
    let mut s = cohort(&["Hemosymbic Mite", "Gray Ogre"]);
    let mite = on_board(&mut s, "Hemosymbic Mite");
    let ogre = on_board(&mut s, "Gray Ogre");
    attack(&mut s, mite);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    set_counters(&mut s, mite, CounterKind::PlusOnePlusOne, 3);
    assert_eq!(pt(&s, ogre), (3, 3));
}

/// A counter that arrives after the damage draws nothing.
#[test]
fn rulings_haliya_needs_the_counter_as_damage_is_dealt() {
    let mut s = cohort(&["Haliya, Ascendant Cadet", "Gray Ogre"]);
    on_board(&mut s, "Haliya, Ascendant Cadet");
    let ogre = on_board(&mut s, "Gray Ogre");
    let cards = hand(&s, 0).len();
    attack(&mut s, ogre);
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    s.assert_life(1, 18);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
}

/// An exiled sorcery keeps sorcery timing.
#[test]
fn rulings_territorial_bruntar_keeps_timing() {
    let mut s = cohort(&["Territorial Bruntar", "Day of Judgment"]);
    on_board(&mut s, "Territorial Bruntar");
    let top = pin_top(&mut s, &["Day of Judgment"])[0];
    enter_battlefield(&mut s, "Mountain");
    s.pass_priority();
    settle(&mut s);
    let exiled = now(&s, top);
    assert!(castable(&mut s, exiled));
    s.advance_to_step(StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "WWWW");
    assert!(!castable(&mut s, exiled));
}

/// CR 702.21a: an opponent targeting the Saboteur discards or loses the spell.
#[test]
fn sunset_saboteur_ward_counters_unless_a_card_is_discarded() {
    for discard in [false, true] {
        let mut s = cohort(&["Sunset Saboteur", "Lightning Bolt", "Gray Ogre"]);
        let saboteur = s.force_permanent_on_battlefield(1, "Sunset Saboteur");
        clear_hand(&mut s, 0);
        let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        // The helper's two passes resolve the ward trigger.
        bolt(&mut s, saboteur);
        if discard {
            select_card(&mut s, fodder);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(named(&s, 1, "Sunset Saboteur"), usize::from(!discard));
        assert_eq!(hand(&s, 0).len(), usize::from(!discard));
    }
}
