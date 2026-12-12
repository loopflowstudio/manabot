//! Tests for cards filed in `src/ody.rs`, in card order.

use managym::state::card::SourceQuality;
use managym::state::permission::LeaveStack;

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, move_to_hand,
        protection, Scenario,
    },
    inspect::{
        card_of, has_action, library_card, now, offered_cards, stack_spell_card, top_spell, zone_of,
    },
    play::{
        activate, cast, cast_card, cast_owned, castable, choose, choose_mode, select_card, settle,
        spend_colorless, spend_named,
    },
};
use managym::state::payment::How;
use managym::{
    agent::action::{Action, ActionSpaceKind, ActionType},
    state::{
        ability::{Effect, PaymentCost},
        card::ActivatedAbilityDefinition,
        effect::{Affected, EffectDuration},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::{Color, Mana, ManaCost},
        zone::ZoneType,
    },
};

#[test]
fn entomb_puts_any_chosen_library_card_into_the_graveyard() {
    let mut s = five_color_setup(&["Entomb", "Gray Ogre"]);
    let ogre = library_card(&s, 0, "Gray Ogre");
    cast_owned(&mut s, "Entomb");
    for _ in 0..4 {
        if offered_cards(&s).contains(&ogre) {
            break;
        }
        s.pass_priority();
    }
    assert!(offered_cards(&s).contains(&ogre));
    let library = s.zone_size(0, ZoneType::Library);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Library, library - 1);
}

/// The caster's opponent draws: the controller when the opponent casts, the
/// opponent when the controller casts.
#[test]
fn standstill_sacrifices_and_the_casters_opponent_draws_three() {
    for caster in [0usize, 1] {
        let mut s = five_color_setup(&["Standstill", "Lightning Bolt"]);
        let standstill = s.force_permanent_on_battlefield(0, "Standstill");
        if caster == 1 {
            s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
            s.set_player_mana_pool(1, "R");
        }
        let bolt = crate::support::game::force_new_card_in_hand(&mut s, caster, "Lightning Bolt");
        s.game_mut().scenario_refresh_priority().unwrap();
        let hands = [
            s.zone_size(0, ZoneType::Hand),
            s.zone_size(1, ZoneType::Hand),
        ];
        crate::support::play::cast_card(&mut s, bolt);
        crate::support::play::target_opponent(&mut s);
        settle(&mut s);
        assert!(s.game().state.permanents[standstill].is_none());
        let opponent = 1 - caster;
        s.assert_zone_size(opponent, ZoneType::Hand, hands[opponent] + 3);
        s.assert_zone_size(caster, ZoneType::Hand, hands[caster] - 1);
    }
}

#[test]
fn cr_118_12_standstill_does_not_draw_after_exile() {
    use crate::support::play::{resolve_top, target_opponent};
    use managym::state::ability::ObjectSelector;

    let mut s = five_color_setup(&["Standstill", "Lightning Bolt"]);
    let standstill = s.force_permanent_on_battlefield(0, "Standstill");
    let enchantment = card_of(&s, standstill);
    // Add an ability to the example's otherwise unnamed exile source.
    let artifact = s.force_permanent_on_battlefield(0, "Forest");
    let source = card_of(&s, artifact);
    s.game_mut().state[source].activated_abilities = vec![ActivatedAbilityDefinition {
        effects: vec![Effect::exile(ObjectSelector::target(
            managym::state::ability::TargetSpec::permanent(
                managym::state::predicate::CardPredicate {
                    card_type: Some(managym::state::card::CardType::Enchantment),
                    ..Default::default()
                },
            ),
        ))],
        ..Default::default()
    }];

    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let hands = [0, 1].map(|player| s.zone_size(player, ZoneType::Hand));

    activate(&mut s, artifact, 0);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(standstill)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, enchantment), Some(ZoneType::Exile));
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    for (player, before) in hands.into_iter().enumerate() {
        s.assert_zone_size(player, ZoneType::Hand, before);
    }
}

/// Its {C} ability is an ordinary fixed mana ability that deals no damage;
/// the any-color ability deals 3 damage to its controller as part of the same
/// mana ability, once, from the land itself, so protection prevents it.
#[test]
fn tarnished_citadel_deals_three_damage_only_with_colored_mana() {
    let mut s = five_color_unfunded_setup(&["Tarnished Citadel", "Sol Ring"]);
    s.allow_priority_floats();
    s.force_permanent_on_battlefield(0, "Tarnished Citadel");
    let ring = move_to_hand(&mut s, "Sol Ring");
    cast_card(&mut s, ring);
    assert!(
        has_action(&s, |a| matches!(a, Action::ActivateAbility { .. })),
        "the colored ability is offered only as an explicit choice"
    );
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 1);
    assert_eq!(s.life(0), 20, "{{C}} paid Sol Ring without damage");

    for protected in [false, true] {
        let mut s = five_color_unfunded_setup(&["Tarnished Citadel"]);
        s.allow_priority_floats();
        let citadel = s.force_permanent_on_battlefield(0, "Tarnished Citadel");
        if protected {
            s.game_mut().apply_continuous(
                None,
                PlayerId(0),
                [Affected::Player(PlayerId(0))],
                protection(SourceQuality::Everything),
                EffectDuration::UntilYourNextTurn,
            );
        }
        activate(&mut s, citadel, 0);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().actions.len(), 5);
        choose_mode(&mut s, 3);
        assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("R"));
        assert!(s.game().state.stack_objects.is_empty(), "no stack");
        assert_eq!(s.life(0), if protected { 20 } else { 17 });
        settle(&mut s);
        assert_eq!(s.life(0), if protected { 20 } else { 17 }, "damage once");
    }
}

/// Under Teferi's Protection the colored activation still adds its mana and
/// its damage is prevented.
#[test]
fn tarnished_citadel_damage_is_prevented_under_teferis_protection() {
    let mut s =
        five_color_unfunded_setup(&["Tarnished Citadel", "Teferi's Protection", "Sol Ring"]);
    s.allow_priority_floats();
    s.set_player_mana_pool(0, "2W");
    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    let citadel = s.force_permanent_on_battlefield(0, "Tarnished Citadel");
    assert!(s
        .game()
        .player_has(PlayerId(0), &protection(SourceQuality::Everything)));
    activate(&mut s, citadel, 0);
    choose_mode(&mut s, 0);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("W"));
    assert_eq!(s.life(0), 20);
}

fn mana_modes(s: &crate::support::game::Scenario) -> Vec<usize> {
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    s.action_space()
        .actions
        .iter()
        .map(|action| match action {
            Action::ChooseMode { mode, .. } => *mode,
            action => panic!("expected a mana color, got {action:?}"),
        })
        .collect()
}

#[test]
fn tarnished_citadel_and_heartbeat_complete_manual_payment() {
    let spell = "Sokka, Bold Boomeranger";
    for (second, life, citadel_first, citadel_color, second_color) in [
        ("Airship Engine Room", 2, true, 1, 1),
        ("Airship Engine Room", 2, true, 3, 0),
        ("Airship Engine Room", 3, true, 1, 1),
        ("Sunbaked Canyon", 3, false, 1, 0),
        ("Sunbaked Canyon", 5, true, 1, 0),
        ("Sunbaked Canyon", 5, false, 1, 0),
    ] {
        let room = second == "Airship Engine Room";
        let mut s =
            five_color_unfunded_setup(&[spell, "Tarnished Citadel", second, "Heartbeat of Spring"]);
        s.game_mut().skip_trivial = false;
        let citadel = s.force_permanent_on_battlefield(0, "Tarnished Citadel");
        let other = s.force_permanent_on_battlefield(0, second);
        let other_ability = usize::from(room);
        s.force_permanent_on_battlefield(0, "Heartbeat of Spring");
        s.game_mut().scenario_set_life(PlayerId(0), life);

        cast_owned(&mut s, spell);
        let offered = |permanent, index| {
            has_action(&s, |action| {
                matches!(action, Action::ActivateAbility { permanent: p, ability_index, .. }
                if *p == permanent && *ability_index == index)
            })
        };
        assert_eq!(offered(citadel, 0), room || life > 3);
        assert!(offered(other, other_ability));
        if citadel_first {
            activate(&mut s, citadel, 0);
            assert_eq!(s.life(0), life - 3);
            assert_eq!(mana_modes(&s), if room { vec![1, 3] } else { vec![1] });
            choose_mode(&mut s, citadel_color);
            activate(&mut s, other, other_ability);
            assert_eq!(mana_modes(&s), [second_color]);
            choose_mode(&mut s, second_color);
        } else {
            activate(&mut s, other, other_ability);
            assert_eq!(s.life(0), life - 1);
            assert_eq!(mana_modes(&s), [second_color]);
            choose_mode(&mut s, second_color);
            activate(&mut s, citadel, 0);
            assert_eq!(mana_modes(&s), [citadel_color]);
            choose_mode(&mut s, citadel_color);
        }
        let ending_life = life - 3 - i32::from(!room);
        assert_eq!(s.life(0), ending_life);
        for land in [citadel, other] {
            assert!(s.game().state.permanents[land].as_ref().unwrap().tapped);
        }
        assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("UR"));
        assert_eq!(s.game().state.stack_objects.len(), 1);
        assert_eq!(
            s.game().state.loss(0).is_some_and(|loss| loss.life_total),
            ending_life <= 0
        );
    }
}

#[test]
fn tarnished_citadel_can_gain_life_before_paying_canyon() {
    // A colorless Citadel tap cannot pay one of these three colored pips.
    for protected in [false, true] {
        let spell = "Sokka, Bold Boomeranger";
        let mut s = five_color_unfunded_setup(&[
            spell,
            "Tarnished Citadel",
            "The Great Henge",
            "Sunbaked Canyon",
        ]);
        s.game_mut().skip_trivial = false;
        let citadel = s.force_permanent_on_battlefield(0, "Tarnished Citadel");
        let henge = (!protected).then(|| s.force_permanent_on_battlefield(0, "The Great Henge"));
        let canyon = s.force_permanent_on_battlefield(0, "Sunbaked Canyon");
        s.game_mut().scenario_set_life(PlayerId(0), 2);
        if protected {
            s.game_mut().apply_continuous(
                None,
                PlayerId(0),
                [Affected::Player(PlayerId(0))],
                protection(SourceQuality::Everything),
                EffectDuration::UntilYourNextTurn,
            );
        }
        let object = move_to_hand(&mut s, spell);
        if !protected {
            s.game_mut().state[object].mana_cost = Some(ManaCost::parse("UGGR"));
        }
        let mut fork = s.clone();
        let before = s.game().state.deterministic_hash();
        assert!(castable(&mut s, object));
        assert_eq!(s.game().state.deterministic_hash(), before);
        cast_card(&mut fork, object);
        assert_eq!(s.game().state.deterministic_hash(), before);
        assert_eq!(s.life(0), 2);
        assert!(!s.game().state.permanents[citadel].as_ref().unwrap().tapped);

        cast_card(&mut s, object);
        activate(&mut s, citadel, 0);
        assert_eq!(s.life(0), if protected { 2 } else { -1 });
        assert_eq!(mana_modes(&s), [1]);
        choose_mode(&mut s, 1);
        if let Some(henge) = henge {
            activate(&mut s, henge, 0);
            assert_eq!(mana_modes(&s), [0]);
            choose_mode(&mut s, 0);
            assert_eq!(s.life(0), 1);
        }
        activate(&mut s, canyon, 0);
        choose_mode(&mut s, 0);
        assert_eq!(s.life(0), if protected { 1 } else { 0 });
        assert_eq!(s.game().state.stack_objects.len(), 1);
    }
}

#[test]
fn tarnished_citadel_still_costs_three_life_beside_angel_of_vitality() {
    let spell = "Sokka, Bold Boomeranger";
    let mut s = five_color_unfunded_setup(&[
        spell,
        "Tarnished Citadel",
        "Sunbaked Canyon",
        "Angel of Vitality",
    ]);
    s.game_mut().skip_trivial = false;
    let citadel = s.force_permanent_on_battlefield(0, "Tarnished Citadel");
    let canyon = s.force_permanent_on_battlefield(0, "Sunbaked Canyon");
    s.force_permanent_on_battlefield(0, "Angel of Vitality");
    s.game_mut().scenario_set_life(PlayerId(0), 3);

    cast_owned(&mut s, spell);
    assert_eq!(
        s.action_space().actions,
        [Action::ActivateAbility {
            player: PlayerId(0),
            permanent: canyon,
            ability_index: 0,
        }]
    );
    activate(&mut s, canyon, 0);
    choose_mode(&mut s, 0); // Red.
    activate(&mut s, citadel, 0);
    choose_mode(&mut s, 1); // Blue.
    assert_eq!(s.life(0), -1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(s.game().state.loss(0).is_some_and(|loss| loss.life_total));
}

fn heartbeat_modal_land() -> (crate::support::game::Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&[
        "Sokka, Bold Boomeranger",
        "Tarnished Citadel",
        "Heartbeat of Spring",
    ]);
    s.game_mut().skip_trivial = false;
    let citadel = s.force_permanent_on_battlefield(0, "Tarnished Citadel");
    s.force_permanent_on_battlefield(0, "Heartbeat of Spring");
    let source = card_of(&s, citadel);
    s.game_mut().state[source].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::mana_choice(["UR", "UG"].map(Mana::parse))],
        ..Default::default()
    }];
    (s, citadel)
}

#[test]
fn heartbeat_bonuses_leave_original_and_bonus_mana_in_the_pool_until_spending() {
    let (mut s, citadel) = heartbeat_modal_land();
    s.force_permanent_on_battlefield(0, "Heartbeat of Spring");
    s.set_player_mana_pool(0, "U");
    let source = card_of(&s, citadel);
    let spell = move_to_hand(&mut s, "Sokka, Bold Boomeranger");

    cast_card(&mut s, spell);
    activate(&mut s, citadel, 0);
    choose_mode(&mut s, 0); // Produce {U}{R}.
    choose_mode(&mut s, 1); // First Heartbeat adds {R}.
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("UURR"));
    // Only the announced spell is on the stack (CR 601.2a); it is not cast.
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(s.game().state.turn.casts.this_turn[0].is_empty());
    assert_eq!(mana_modes(&s), [0, 1]);
    choose_mode(&mut s, 0); // Second Heartbeat adds {U}.

    let cast = top_spell(&s);
    assert_eq!(cast.object, now(&s, spell));
    let spent = cast.spent.mana();
    assert_eq!(
        spent.iter().map(|unit| unit.color).collect::<Vec<_>>(),
        [Color::Blue as u8, Color::Red as u8]
    );
    // The oldest blue was already floating before the cast. Red came from
    // the Citadel, which produced it before Heartbeat added another red.
    assert!(spent[0].source.is_none());
    assert!(spent[1]
        .source
        .is_some_and(|origin| origin.object == source));
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("UUR"));
}

#[test]
fn heartbeat_bonus_keeps_the_generic_spend_choice() {
    let (mut s, citadel) = heartbeat_modal_land();
    let object = move_to_hand(&mut s, "Sokka, Bold Boomeranger");
    s.game_mut().state[object].mana_cost = Some(ManaCost::parse("1U"));

    cast_card(&mut s, object);
    activate(&mut s, citadel, 0);
    choose_mode(&mut s, 0); // Produce {U}{R}.
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("UR"));
    assert_eq!(mana_modes(&s), [0, 1]);
    choose_mode(&mut s, 0); // Heartbeat adds {U}.
    spend_named(&mut s, |label| label.contains("{U}"));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("R"));
}

#[test]
fn the_great_henge_funds_an_announced_life_fee_after_canyon() {
    let mut s = five_color_unfunded_setup(&["Gray Ogre", "Sunbaked Canyon", "The Great Henge"]);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let canyon = s.force_permanent_on_battlefield(0, "Sunbaked Canyon");
    let henge = s.force_permanent_on_battlefield(0, "The Great Henge");
    let object = s.game().state.permanents[source].as_ref().unwrap().object;
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::Life(2)],
        mana_cost: ManaCost::parse("GGR"),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    s.game_mut().skip_trivial = false;
    s.game_mut().scenario_set_life(PlayerId(0), 2);

    activate(&mut s, source, 0);
    activate(&mut s, canyon, 0);
    assert_eq!(s.life(0), 1);
    assert_eq!(mana_modes(&s), [0]);
    choose_mode(&mut s, 0);
    activate(&mut s, henge, 0);
    assert_eq!(s.life(0), 3);
    choose_mode(&mut s, 0);
    assert_eq!(s.life(0), 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn tarnished_citadel_and_the_great_henge_change_another_mana_source() {
    let player = PlayerId(0);
    for (name, life, count) in [
        ("Tarnished Citadel", 28, 2),
        ("The Great Henge", 22, 1),
        ("Sunbaked Canyon", 25, 1),
    ] {
        let mut s = five_color_unfunded_setup(&[
            name,
            "Island",
            "Angel of Vitality",
            "Raucous Audience",
            "Solemn Simulacrum",
        ]);
        let sources: Vec<_> = (0..count)
            .map(|_| s.force_permanent_on_battlefield(0, name))
            .collect();
        let audience = s.force_permanent_on_battlefield(0, "Raucous Audience");
        clear_summoning_sickness(&mut s, audience);
        s.force_permanent_on_battlefield(0, "Angel of Vitality");
        let island =
            (name == "Sunbaked Canyon").then(|| s.force_permanent_on_battlefield(0, "Island"));
        s.game_mut().scenario_set_life(player, life);
        s.allow_priority_floats();
        let spell = move_to_hand(&mut s, "Solemn Simulacrum");
        assert!(castable(&mut s, spell), "{name} at {life}");
        cast_card(&mut s, spell);
        let offered = |s: &_, source| {
            has_action(s, |action| {
                matches!(action, Action::ActivateAbility { permanent, ability_index: 0, .. }
                if *permanent == source)
            })
        };
        assert_eq!(offered(&s, audience), name != "The Great Henge");
        assert_eq!(offered(&s, sources[0]), name != "Sunbaked Canyon");
        match name {
            "Tarnished Citadel" => {
                activate(&mut s, sources[0], 0);
                choose_mode(&mut s, 1);
                assert!(!offered(&s, sources[1]));
                activate(&mut s, audience, 0);
                choose_mode(&mut s, 0);
                activate(&mut s, sources[1], 0);
                choose_mode(&mut s, 0);
                assert_eq!(s.life(0), 22);
            }
            "The Great Henge" => {
                activate(&mut s, sources[0], 0);
                choose_mode(&mut s, 0);
                activate(&mut s, audience, 0);
                choose_mode(&mut s, 0);
                assert_eq!(s.life(0), 25);
            }
            "Sunbaked Canyon" => {
                activate(&mut s, audience, 0);
                choose_mode(&mut s, 0);
                activate(&mut s, sources[0], 0);
                choose_mode(&mut s, 0);
                let permanent = island.unwrap();
                choose(&mut s, |action| {
                    *action == Action::TapForMana { player, permanent }
                });
                assert_eq!(s.life(0), 24);
            }
            _ => unreachable!(),
        }
        assert_eq!(top_spell(&s).object, now(&s, spell));
    }
}

#[test]
fn foundations_5e_zombify() {
    use crate::support::game::{five_color_setup, move_card};
    use crate::support::inspect::{card_of, offered_targets, permanent, permanent_of};
    use crate::support::play::{cast, settle};
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Zombify", "Gray Ogre"]);
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let ours = card_of(&s, ours);
    let ours = move_card(&mut s, ours, ZoneType::Graveyard);
    let theirs = card_of(&s, theirs);
    let theirs = move_card(&mut s, theirs, ZoneType::Graveyard);
    let land = card_of(&s, land);
    let land = move_card(&mut s, land, ZoneType::Graveyard);
    cast(&mut s, "Zombify");
    let offers = offered_targets(&s);
    assert_eq!(offers, [Target::GraveyardCard(ours)]);
    assert!(!offers.contains(&Target::GraveyardCard(theirs)));
    assert!(!offers.contains(&Target::GraveyardCard(land)));
    assert!(s.choose_target(Target::GraveyardCard(ours)));
    settle(&mut s);
    let returned = permanent_of(&s, ours).expect("returned");
    assert!(!permanent(&s, returned).tapped);
}

#[test]
fn cr_701_24c_recoup_exiles_zenith_and_still_shuffles() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{library, top_spell, zone_of},
        play::{cast, cast_card, choose_mode, settle, spend_colorless},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Recoup", "Black Sun's Zenith"]);
    let zenith = plant_in_graveyard(&mut s, 0, "Black Sun's Zenith");
    cast(&mut s, "Recoup");
    assert!(s.choose_target(Target::GraveyardCard(zenith)));
    spend_colorless(&mut s);
    settle(&mut s);
    let before = library(&s, 0);
    s.set_player_mana_pool(0, "1BB");
    cast_card(&mut s, zenith);
    choose_mode(&mut s, 1);
    assert!((top_spell(&s).leave_stack == LeaveStack::Exile));
    settle(&mut s);
    assert_eq!(zone_of(&s, zenith), Some(ZoneType::Exile));
    let after = library(&s, 0);
    assert_eq!(after.len(), before.len());
    assert!(after != before, "the library must still shuffle");
}

#[test]
fn cr_601_2c_flashback_spell_cannot_target_itself_in_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        play::{cast, cast_card, settle, spend_colorless},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Recoup", "Black Sun's Zenith"]);
    let zenith = plant_in_graveyard(&mut s, 0, "Black Sun's Zenith");
    let recoup = plant_in_graveyard(&mut s, 0, "Recoup");
    cast(&mut s, "Recoup");
    assert!(s.choose_target(Target::GraveyardCard(recoup)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.set_player_mana_pool(0, "3R");
    cast_card(&mut s, recoup);
    assert!(
        !s.choose_target(Target::GraveyardCard(recoup)),
        "the spell being cast has left the graveyard"
    );
    assert!(s.choose_target(Target::GraveyardCard(zenith)));
}

/// Player 0 casts `target`, then Syncopate with X = `x` on it, and Syncopate
/// resolves with `spare` colorless left: the stop is the spell's
/// controller's pay-{X}-or-not decision. Each payment uses an exact pool.
fn syncopate_against(target: &str, pool: &str, x: usize, spare: usize) -> (Scenario, ObjectId) {
    let mut s = five_color_unfunded_setup(&["Syncopate", target]);
    s.set_player_mana_pool(0, pool);
    let spell = move_to_hand(&mut s, target);
    cast_card(&mut s, spell);
    let spell = stack_spell_card(&s, target);
    s.set_player_mana_pool(0, &format!("{x}U"));
    cast(&mut s, "Syncopate");
    choose_mode(&mut s, x);
    assert!(s.choose_target(Target::StackSpell(spell)));
    s.set_player_mana_pool(0, &spare.to_string());
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    (s, spell)
}

/// Syncopate's {X} is the value announced as it was cast (CR 107.3a), and a
/// spell countered this way goes to exile, not its owner's graveyard.
#[test]
fn syncopate_counters_and_exiles_unless_x_is_paid() {
    // Declined: countered into exile.
    let (mut s, ogre) = syncopate_against("Gray Ogre", "2R", 2, 2);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    s.assert_zone_size(0, ZoneType::Graveyard, 1);

    // Paid: the spell resolves.
    let (mut s, _) = syncopate_against("Gray Ogre", "2R", 2, 2);
    assert!(s.take_action_by_type(ActionType::PayCost));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);

    // One short of X = 2: declining is the only answer.
    let (s, _) = syncopate_against("Gray Ogre", "2R", 2, 1);
    let space = s.action_space();
    assert_eq!(space.actions.len(), 1);
    assert_eq!(space.actions[0].action_type(), ActionType::DeclineChoice);
}

/// With X = 0 the controller may still choose to pay {0} or decline
/// (CR 118.5).
#[test]
fn syncopate_for_zero_is_still_a_choice() {
    let (mut s, _) = syncopate_against("Gray Ogre", "2R", 0, 0);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);

    let (mut s, ogre) = syncopate_against("Gray Ogre", "2R", 0, 0);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
}

/// A spell that can't be countered isn't countered by declining, so it isn't
/// exiled either (CR 101.2): it resolves.
#[test]
fn syncopate_cannot_exile_an_uncounterable_spell() {
    let (mut s, _) = syncopate_against("Howlpack Piper", "3G", 1, 0);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Howlpack Piper").len(), 1);
}

#[test]
fn standstill_sacrifices_only_for_the_first_trigger_to_resolve() {
    use crate::support::play::{resolve_top, target_opponent};
    let mut s = five_color_setup(&["Standstill", "Lightning Bolt"]);
    let standstill = s.force_permanent_on_battlefield(0, "Standstill");
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    for _ in 0..2 {
        cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
    }
    assert_eq!(s.game().state.stack_objects.len(), 4);
    let hand = s.zone_size(1, ZoneType::Hand);
    resolve_top(&mut s);
    assert!(s.game().state.permanents[standstill].is_none());
    s.assert_zone_size(1, ZoneType::Hand, hand + 3);
    settle(&mut s);
    s.assert_zone_size(1, ZoneType::Hand, hand + 3);
}

/// {5} makes exactly one of each color.
#[test]
fn crystal_quarry_makes_one_of_each_color() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::can_cast,
        play::{cast_card, settle},
    };

    let mut s = five_color_unfunded_setup(&["Crystal Quarry", "Sliver Overlord"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    s.force_permanent_on_battlefield(0, "Crystal Quarry");
    let overlord = force_new_card_in_hand(&mut s, 0, "Sliver Overlord");
    s.set_player_mana_pool(0, "5");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, overlord));
    cast_card(&mut s, overlord);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Sliver Overlord").len(),
        1
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn petrified_field_returns_a_land_card() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{now, zone_of},
        play::{activate, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Petrified Field"]);
    let field = s.force_permanent_on_battlefield(0, "Petrified Field");
    let island = plant_in_graveyard(&mut s, 0, "Island");
    activate(&mut s, field, 0);
    assert!(s.choose_target(Target::GraveyardCard(island)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, island)), Some(ZoneType::Hand));
    assert!(s
        .battlefield_permanents_named(0, "Petrified Field")
        .is_empty());
}

#[test]
fn deserted_temple_untaps_a_land() {
    use crate::support::{
        game::five_color_setup,
        inspect::tapped,
        play::{activate, settle, spend_colorless},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Deserted Temple"]);
    let temple = s.force_permanent_on_battlefield(0, "Deserted Temple");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().state.permanents[forest]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.set_player_mana_pool(0, "1");
    activate(&mut s, temple, 0);
    assert!(s.choose_target(Target::Permanent(forest)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(!tapped(&s, forest));
}

/// Seize the Day: untaps the creature and adds one combat phase followed by
/// a main phase; flashback from the graveyard exiles it.
#[test]
fn seize_the_day_untaps_and_adds_a_combat_phase() {
    use crate::support::play::{cast, settle};
    let mut s = five_color_setup(&["Seize the Day", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    cast(&mut s, "Seize the Day");
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert!(!s.game().state.permanents[ogre].as_ref().unwrap().tapped);
    let turn = &s.game().state.turn;
    assert_eq!(turn.additional_combats.len(), 1);
    assert!(turn.additional_combats[0].followed_by_main);
}

/// Seize the Day can target a creature that is already untapped; the extra
/// combat and main phase are still added.
#[test]
fn seize_the_day_can_target_an_untapped_creature() {
    use crate::support::play::{cast, settle, spend_colorless};
    let mut s = five_color_setup(&["Seize the Day", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Seize the Day");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(!s.game().state.permanents[ogre].as_ref().unwrap().tapped);
    assert_eq!(s.game().state.turn.additional_combats.len(), 1);
}

/// CR 608.2b: if the target creature is gone, Seize the Day does not resolve,
/// so it adds neither a combat phase nor a main phase.
#[test]
fn seize_the_day_fizzles_without_extra_phases_when_its_target_is_illegal() {
    use crate::support::{
        game::move_card,
        play::{cast, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Seize the Day", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Seize the Day");
    spend_colorless(&mut s);
    let ogre_card = card_of(&s, ogre);
    move_card(&mut s, ogre_card, ZoneType::Exile);
    settle(&mut s);
    assert!(s.game().state.turn.additional_combats.is_empty());
}

/// Seize the Day cast through High Fae Trickster during the opponent's main
/// phase adds a combat in which that opponent is the attacking player; cast
/// in their upkeep, it only untaps the creature.
#[test]
fn seize_the_day_cast_on_an_opponents_turn_gives_that_opponent_the_extra_combat() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Seize the Day", "Gray Ogre", "High Fae Trickster"]);
    s.force_permanent_on_battlefield(0, "High Fae Trickster");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_until(
        |s| {
            s.active_player() == 1
                && s.current_step() == StepKind::Main
                && s.action_space().kind == ActionSpaceKind::Priority
                && s.action_space().player == Some(PlayerId(0))
        },
        "player 0 never got priority in the opponent's main phase".into(),
    );
    let seize = crate::support::game::force_new_card_in_hand(&mut s, 0, "Seize the Day");
    s.set_player_mana_pool(0, "20RRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, seize);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "the extra combat never asked for attackers".into(),
    );
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.active_player(), 1);
    assert!(s.game().state.turn.additional_combats.is_empty());
    assert!(s.game().state.turn.combat_followed_by_main);
}

/// Cast outside any main phase, Seize the Day untaps the target and adds
/// nothing else.
#[test]
fn seize_the_day_cast_outside_a_main_phase_only_untaps() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Seize the Day", "Gray Ogre", "High Fae Trickster"]);
    s.force_permanent_on_battlefield(0, "High Fae Trickster");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.advance_until(
        |s| {
            s.active_player() == 1
                && s.current_step() == StepKind::Upkeep
                && s.action_space().kind == ActionSpaceKind::Priority
                && s.action_space().player == Some(PlayerId(0))
        },
        "player 0 never got priority in the opponent's upkeep".into(),
    );
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let seize = crate::support::game::force_new_card_in_hand(&mut s, 0, "Seize the Day");
    s.set_player_mana_pool(0, "20RRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, seize);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(!s.game().state.permanents[ogre].as_ref().unwrap().tapped);
    assert!(s.game().state.turn.additional_combats.is_empty());
}
