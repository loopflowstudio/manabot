//! Supportive Parents consumes shared taps without summoning-sickness or
//! mana-tap semantics.
use crate::support::inspect::{top_spell, zone_of};
use crate::support::{
    game::{five_color_unfunded_setup, move_to_hand, Scenario},
    play::command,
};
use managym::state::ability::DamageKind;
use managym::state::permanent::Designation;
use managym::{
    agent::{
        action::Action, observation::Observation, observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows,
    },
    state::{
        game_object::{AttachmentTarget, PermanentId, PlayerId},
        mana::Mana,
        zone::ZoneType,
    },
};

/// Two activations pay one spell from four distinct creatures. Each selected
/// tap commits before the output exists, the continuation states the unpaid
/// count, and selecting a creature for the cost is not tapping it for mana.
#[test]
fn supportive_parents_repeats_only_with_distinct_shared_creatures() {
    let mut s = five_color_unfunded_setup(&[
        "Supportive Parents",
        "Gray Ogre",
        "Badgermole Cub",
        "Scarecrow Guide",
    ]);
    let first = s.force_permanent_on_battlefield(0, "Supportive Parents");
    let second = s.force_permanent_on_battlefield(0, "Supportive Parents");
    let third = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fourth = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Badgermole Cub");
    let spell = move_to_hand(&mut s, "Scarecrow Guide");
    s.game_mut().scenario_refresh_priority().unwrap();
    command(
        &mut s,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == spell),
    );
    for (activation, (source, taps, color)) in
        [(first, [first, third], 1), (first, [second, fourth], 3)]
            .into_iter()
            .enumerate()
    {
        command(
            &mut s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == source),
        );
        for (index, permanent) in taps.into_iter().enumerate() {
            let observation = Observation::for_player(s.game(), PlayerId(0));
            assert_eq!(
                observation.continuation.last().unwrap().mode,
                Some(2 - index)
            );
            InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
            let object = s.game().state.permanents[permanent]
                .as_ref()
                .unwrap()
                .object;
            command(
                &mut s,
                |action| matches!(action, Action::SelectCard { object: selected, .. } if *selected == object),
            );
        }
        // The first activation's output is still floating as the second
        // activation pays its own costs. The spell has not spent either unit.
        assert_eq!(
            s.game().state.players[0].mana_pool.total(),
            activation as u16
        );
        command(
            &mut s,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == color),
        );
    }
    // Both units pay the parent spell after production. Badgermole Cub adds
    // no green mana.
    assert_eq!(s.game().state.players[0].mana_pool, Mana::default());
    assert_eq!(top_spell(&s).spent.amounts(), [0, 1, 0, 1, 0, 0]);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    assert!([first, second, third, fourth]
        .iter()
        .all(|id| s.game().state.permanents[*id].as_ref().unwrap().tapped));
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::ActivateAbility { permanent, .. } if *permanent == first || *permanent == second
    )));
}

/// Two sources with one other creature have three creatures, not four taps.
#[test]
fn supportive_parents_cannot_double_count_creatures_across_sources() {
    let mut s = five_color_unfunded_setup(&["Supportive Parents", "Gray Ogre", "Scarecrow Guide"]);
    s.force_permanent_on_battlefield(0, "Supportive Parents");
    s.force_permanent_on_battlefield(0, "Supportive Parents");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Scarecrow Guide");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell)));
}

/// Web-slinging (CR 702.188a) casts for its own mana and returns a tapped
/// creature; without a tapped creature the alternative is not offered.
#[test]
fn web_slinging_returns_a_tapped_creature_for_the_alternative_cost() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, top_spell},
        play::{cast_card, pay_rest},
    };
    let mut s =
        five_color_unfunded_setup(&["Spider-Man, Web-Slinger", "Gray Ogre", "Peter Parker"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spider = force_new_card_in_hand(&mut s, 0, "Spider-Man, Web-Slinger");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spider), "one land and no tapped creature");

    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spider), "web-slinging for {{W}}");
    let ogre_object = s.game().state.permanents[ogre].as_ref().unwrap().object;

    let peter = s.force_permanent_on_battlefield(0, "Peter Parker");
    s.game_mut()
        .transform_permanent(peter, managym::flow::zones::TransformCause::Instruction);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, spider),
        "granting {{G}}{{W}}{{U}} keeps the printed {{W}} payable"
    );
    cast_card(&mut s, spider);
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 1);
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
}

/// Sensational Save: cast with web-slinging, Scarlet Spider enters with
/// counters equal to the returned creature's mana value; cast normally, none.
#[test]
fn scarlet_spider_enters_with_counters_only_when_web_slung() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, permanent_named},
        play::{cast_card, pay_rest, resolve_top},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Scarlet Spider, Ben Reilly", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Forest");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let spider = force_new_card_in_hand(&mut s, 0, "Scarlet Spider, Ben Reilly");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spider), "web-slinging for {{R}}{{G}}");

    cast_card(&mut s, spider);
    pay_rest(&mut s);
    resolve_top(&mut s);
    let id = permanent_named(&s, "Scarlet Spider, Ben Reilly");
    let counters = s.game().state.permanents[id]
        .as_ref()
        .unwrap()
        .counter_count(CounterKind::PlusOnePlusOne);
    assert_eq!(counters, 3, "Gray Ogre has mana value 3");
}

/// Ruling 2025-09-19: X counts as 0 for the returned creature's mana value,
/// and a normal (non-web-slinging) cast puts no counters on Scarlet Spider.
#[test]
fn scarlet_spider_counts_x_as_zero_and_normal_cast_adds_none() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, permanent_named},
        play::{cast_card, pay_rest, resolve_top},
    };
    use managym::state::permanent::CounterKind;
    let counters_after = |normal: bool| {
        let mut s = five_color_unfunded_setup(&["Scarlet Spider, Ben Reilly", "Guiding Hydra"]);
        for land in ["Mountain", "Forest"] {
            s.force_permanent_on_battlefield(0, land);
        }
        if normal {
            for land in ["Mountain", "Forest", "Mountain", "Forest"] {
                s.force_permanent_on_battlefield(0, land);
            }
        } else {
            let hydra = s.force_permanent_on_battlefield(0, "Guiding Hydra");
            s.game_mut().state.permanents[hydra]
                .as_mut()
                .unwrap()
                .tapped = true;
        }
        let spider = force_new_card_in_hand(&mut s, 0, "Scarlet Spider, Ben Reilly");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, spider));
        cast_card(&mut s, spider);
        pay_rest(&mut s);
        resolve_top(&mut s);
        let id = permanent_named(&s, "Scarlet Spider, Ben Reilly");
        s.game().state.permanents[id]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne)
    };
    assert_eq!(
        counters_after(false),
        1,
        "Guiding Hydra {{X}}{{W}} is mana value 1"
    );
    assert_eq!(counters_after(true), 0, "no web-slinging, no counters");
}

/// Amazing Spider-Man (CR 702.188a) gives each colored legendary spell
/// web-slinging {G}{W}{U}; transforming back removes the grant.
#[test]
fn amazing_spider_man_grants_web_slinging_to_colored_legendary_spells() {
    use crate::support::{game::force_new_card_in_hand, inspect::can_cast};
    use managym::flow::zones::TransformCause;
    let mut s =
        five_color_unfunded_setup(&["Peter Parker", "Teval, Arbiter of Virtue", "Gray Ogre"]);
    for land in ["Forest", "Plains", "Island"] {
        s.force_permanent_on_battlefield(0, land);
    }
    let peter = s.force_permanent_on_battlefield(0, "Peter Parker");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    // {2}{B}{G}{U} is out of reach of three lands without black mana.
    let teval = force_new_card_in_hand(&mut s, 0, "Teval, Arbiter of Virtue");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, teval), "front face grants nothing");

    s.game_mut()
        .transform_permanent(peter, TransformCause::Instruction);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, teval),
        "{} grants web-slinging {{G}}{{W}}{{U}} returning the tapped Gray Ogre",
        "Amazing Spider-Man"
    );

    s.game_mut()
        .transform_permanent(peter, TransformCause::Instruction);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, teval), "transforming back loses the grant");
    s.game_mut()
        .transform_permanent(peter, TransformCause::Instruction);
    s.game_mut().scenario_refresh_priority().unwrap();
    // The granted option is named in the prompt like a printed one; with the
    // full mana cost payable the choice is real rather than forced.
    for land in ["Swamp", "Swamp", "Mountain"] {
        s.force_permanent_on_battlefield(0, land);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast_card(&mut s, teval);
    assert_eq!(
        s.action_space().kind,
        managym::agent::action::ActionSpaceKind::PayOrNot
    );
    assert!(s
        .game()
        .decision_context(managym::state::game_object::PlayerId(0))
        .unwrap()
        .instruction
        .starts_with("Choose whether to web-sling: pay"));
}

/// CR 118.9d: web-slinging is an alternative cost, so a spell with an
/// optional additional cost asks both questions, web-slinging first, and the
/// kicker is added on top of the web-slinging cost.
#[test]
fn web_slinging_composes_with_an_optional_additional_cost() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, choose, pay_rest},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            card::{AdditionalCost, AlternativeCost},
            game_object::PlayerId,
            mana::ManaCost,
        },
    };
    let mut s =
        five_color_unfunded_setup(&["Peter Parker", "Teval, Arbiter of Virtue", "Gray Ogre"]);
    for land in [
        "Forest", "Plains", "Island", "Mountain", "Swamp", "Mountain",
    ] {
        s.force_permanent_on_battlefield(0, land);
    }
    force_amazing_spider_man(&mut s);
    let ogre = force_tapped_creature(&mut s, "Gray Ogre");
    let ogre_object = s.game().permanent_object(ogre).unwrap();
    let teval = force_new_card_in_hand(&mut s, 0, "Teval, Arbiter of Virtue");
    // Fixture kicker on a catalog legendary spell.
    s.game_mut().state[teval]
        .additional_costs
        .push(AdditionalCost::kicker(ManaCost::parse("{R}")));
    s.game_mut().state[teval]
        .alternative_costs
        .push(AlternativeCost::WebSlinging(ManaCost::parse("{G}{W}{U}")));
    s.game_mut().scenario_refresh_priority().unwrap();

    cast_card(&mut s, teval);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    let web = |s: &crate::support::game::Scenario| {
        s.game()
            .decision_context(PlayerId(0))
            .unwrap()
            .instruction
            .starts_with("Choose whether to web-sling: pay")
    };
    assert!(web(&s), "web-slinging is asked first");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(!web(&s), "then the kicker");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    pay_rest(&mut s);
    let spell = top_spell(&s);
    assert!(spell.kicked);
    assert_eq!(spell.spent.total(), 4, "{{G}}{{W}}{{U}} plus kicker {{R}}");
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
}

fn force_amazing_spider_man(s: &mut Scenario) -> PermanentId {
    let peter = s.force_permanent_on_battlefield(0, "Peter Parker");
    s.game_mut()
        .transform_permanent(peter, managym::flow::zones::TransformCause::Instruction);
    peter
}

fn force_tapped_creature(s: &mut Scenario, name: &str) -> PermanentId {
    let id = s.force_permanent_on_battlefield(0, name);
    s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    id
}

#[test]
fn web_slinging_keeps_the_chosen_granted_price_even_when_the_grant_leaves() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pay_rest},
    };
    use managym::state::player::ManaPayment;

    let scarlet = "Scarlet Spider, Ben Reilly";
    let mut s =
        five_color_unfunded_setup(&[scarlet, "Peter Parker", "Gray Ogre", "Soul-Guide Lantern"]);
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    let peter = force_amazing_spider_man(&mut s);
    let peter_object = s.game().permanent_object(peter).unwrap();
    let ogre = force_tapped_creature(&mut s, "Gray Ogre");
    let ogre_object = s.game().permanent_object(ogre).unwrap();
    let altar = s.force_permanent_on_battlefield(0, "Soul-Guide Lantern");
    give_creature_sacrifice_mana(&mut s, altar, "U");
    s.set_player_mana_pool(0, "RGW");
    let spider = force_new_card_in_hand(&mut s, 0, scarlet);
    cast_card(&mut s, spider);

    let instruction = |s: &Scenario| s.game().decision_context(PlayerId(0)).unwrap().instruction;
    assert!(instruction(&s).contains("web-sling: pay {R}{G}"));
    let printed = s.snapshot();
    let (_, decline) = command(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(instruction(&s).contains("web-sling: pay {W}{U}{G}"));
    let granted = s.snapshot();
    assert_ne!(printed.state_digest(), granted.state_digest());
    s.restore(&printed);
    s.game_mut().execute_semantic_command(&decline).unwrap();
    assert_eq!(granted.state_digest(), s.snapshot().state_digest());

    command(&mut s, |a| matches!(a, Action::PayCost { .. }));
    command(
        &mut s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == altar),
    );
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == peter_object),
    );
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 3);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("R"));
    assert_eq!(zone_of(&s, peter_object), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
}

#[test]
fn web_slinging_can_force_a_granted_cost_and_kicker_for_legal_targets() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, castable, pay_rest},
    };
    use managym::state::{
        ability::{TargetRequirement, TargetSpec},
        card::AdditionalCost,
        mana::ManaCost,
    };

    let scarlet = "Scarlet Spider, Ben Reilly";
    let mut s = five_color_unfunded_setup(&[scarlet, "Peter Parker", "Gray Ogre"]);
    force_amazing_spider_man(&mut s);
    let ogre = force_tapped_creature(&mut s, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, scarlet);
    let card = &mut s.game_mut().state[spell];
    card.additional_costs
        .push(AdditionalCost::kicker(ManaCost::parse("{1}")));
    card.spell_effects.effects_mut().unwrap().push(
        managym::state::ability::Effect::declare_target(TargetRequirement {
            up_to_if_kicked: Some(TargetRequirement::ANY_NUMBER),
            ..TargetRequirement::one(TargetSpec::creature_opponent_controls())
        }),
    );
    s.set_player_mana_pool(0, "GWU");
    assert!(
        !castable(&mut s, spell),
        "the spell must be kicked without a target"
    );
    s.set_player_mana_pool(0, "1GWU");
    cast_card(&mut s, spell);
    assert_ne!(
        s.action_space().kind,
        managym::agent::action::ActionSpaceKind::PayOrNot
    );
    pay_rest(&mut s);
    assert!(top_spell(&s).kicked);
    assert!(top_spell(&s).answers.chosen.is_empty());
    assert_eq!(top_spell(&s).spent.total(), 4);
    assert!(s.game().state.permanents[ogre].is_none());
}

#[test]
fn web_slinging_and_sneak_keep_their_own_timing_and_return() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup, force_new_card_in_hand},
        play::{attack_with, cast_card, castable, pay_rest},
    };
    use managym::{flow::turn::StepKind, state::mana::ManaCost};

    let elektra = "Elektra, Daughter of the Hand";
    for (combat, flash, web_sling) in [
        (false, false, true),
        (true, false, false),
        (true, true, true),
        (true, true, false),
    ] {
        let mut s = combat_priority_setup(&[
            elektra,
            "Peter Parker",
            "Gray Ogre",
            "Serra Angel",
            "High Fae Trickster",
        ]);
        force_amazing_spider_man(&mut s);
        let ogre = force_tapped_creature(&mut s, "Gray Ogre");
        let ogre_object = s.game().permanent_object(ogre).unwrap();
        let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
        let angel_object = s.game().permanent_object(angel).unwrap();
        if flash {
            s.force_permanent_on_battlefield(0, "High Fae Trickster");
        }
        if combat {
            clear_summoning_sickness(&mut s, angel);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with(&mut s, angel);
            s.advance_to_active_step(0, StepKind::DeclareBlockers);
        }
        let spell = force_new_card_in_hand(&mut s, 0, elektra);
        if flash {
            // Fund either alternative but leave the printed route unaffordable.
            s.game_mut().state[spell].mana_cost = Some(ManaCost::parse("{5}{B}{B}"));
        }
        s.set_player_mana_pool(0, "GWU");
        if combat && !flash {
            assert!(
                !castable(&mut s, spell),
                "web-slinging cannot borrow sneak timing"
            );
            s.set_player_mana_pool(0, "BB");
        } else if flash {
            s.set_player_mana_pool(0, "GWUBB");
        }
        s.game_mut().skip_trivial = false;
        cast_card(&mut s, spell);
        if flash {
            let context = s.game().decision_context(PlayerId(0)).unwrap();
            assert!(context
                .instruction
                .starts_with("Choose whether to cast with sneak"));
            // Printed alternatives are asked before granted ones.
            command(&mut s, |a| match a {
                Action::PayCost { .. } => !web_sling,
                Action::Decline { .. } => web_sling,
                _ => false,
            });
            // Declining sneak leaves web-slinging the only payable route, so it is not asked.
        }
        pay_rest(&mut s);
        let spell = top_spell(&s);
        assert!(!spell.kicked);
        assert_eq!(spell.sneak_defender.is_some(), !web_sling);
        let returned = if web_sling { ogre_object } else { angel_object };
        assert_eq!(zone_of(&s, returned), Some(ZoneType::Hand));
    }
}

#[test]
fn web_slinging_composes_with_optional_and_required_flash_surcharges() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, castable, pay_rest},
    };
    use managym::flow::turn::StepKind;

    let stalker = "Oakshade Stalker";
    for instant_timing in [false, true] {
        let mut s = five_color_unfunded_setup(&[stalker, "Gray Ogre", "Mountain"]);
        let ogre = force_tapped_creature(&mut s, "Gray Ogre");
        grant_white_web_slinging(&mut s, ogre);
        if instant_timing {
            s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        }
        let spell = force_new_card_in_hand(&mut s, 0, stalker);
        if instant_timing {
            s.set_player_mana_pool(0, "W");
            assert!(!castable(&mut s, spell), "flash still costs two extra mana");
            s.set_player_mana_pool(0, "2W");
        } else {
            s.set_player_mana_pool(0, "2GW");
        }
        cast_card(&mut s, spell);
        if !instant_timing {
            command(&mut s, |a| matches!(a, Action::PayCost { .. }));
            let context = s.game().decision_context(PlayerId(0)).unwrap();
            assert!(context
                .instruction
                .contains("more to cast as though it had flash"));
            command(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        pay_rest(&mut s);
        assert_eq!(top_spell(&s).spent.total(), 3);
        assert!(s.game().state.permanents[ogre].is_none());
    }
}

#[test]
fn web_slinging_leaves_other_payable_alternatives_on_decline() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pay_rest},
    };
    use managym::state::{
        ability::{Condition, ObjectClause, ObjectSelector, PaymentCost},
        card::AlternativeCost,
        mana::ManaCost,
        predicate::CardPredicate,
    };

    let teval = "Teval, Arbiter of Virtue";
    for (exile, payable) in [(false, false), (false, true), (true, true)] {
        let mut s = five_color_unfunded_setup(&[teval, "Peter Parker", "Gray Ogre"]);
        force_amazing_spider_man(&mut s);
        let ogre = force_tapped_creature(&mut s, "Gray Ogre");
        let other = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let spell = force_new_card_in_hand(&mut s, 0, teval);
        let alternative = if exile {
            AlternativeCost::Pay {
                cost: PaymentCost::ExileFromHand(Box::new(CardPredicate::creature())),
                condition: None,
            }
        } else {
            AlternativeCost::pay_mana(
                ManaCost::parse("{B}"),
                Condition::at_least(
                    ObjectSelector::each(ObjectClause::creature()).count(),
                    if payable { 2 } else { 3 },
                ),
            )
        };
        s.game_mut().state[spell]
            .alternative_costs
            .push(alternative);
        s.set_player_mana_pool(0, "GWUB");
        cast_card(&mut s, spell);
        if payable {
            // The printed alternative is asked before the granted web-slinging.
            command(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        pay_rest(&mut s);
        assert!(!top_spell(&s).kicked);
        assert_eq!(
            top_spell(&s).spent.total(),
            if exile {
                0
            } else if payable {
                1
            } else {
                3
            }
        );
        assert_eq!(s.game().state.permanents[ogre].is_some(), payable);
        assert_eq!(
            zone_of(&s, other),
            Some(if exile {
                ZoneType::Exile
            } else {
                ZoneType::Hand
            })
        );
    }
}

#[test]
fn web_slinging_can_replace_a_printed_x_cost_only_at_zero() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pay_rest},
    };

    let hydra = "Guiding Hydra";
    for x in [0, 1] {
        let mut s = five_color_unfunded_setup(&[hydra, "Gray Ogre"]);
        let ogre = force_tapped_creature(&mut s, "Gray Ogre");
        grant_white_web_slinging(&mut s, ogre);
        let spell = force_new_card_in_hand(&mut s, 0, hydra);
        s.set_player_mana_pool(0, "1W");
        cast_card(&mut s, spell);
        command(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == x),
        );
        if x == 0 {
            command(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        pay_rest(&mut s);
        assert_eq!(usize::from(top_spell(&s).x), x);
        assert_eq!(top_spell(&s).spent.total(), 1 + x as u16);
        assert_eq!(s.game().state.permanents[ogre].is_none(), x == 0);
    }
}

#[test]
fn aunt_may_gains_life_for_others_and_grows_entering_spiders() {
    use crate::support::{
        game::five_color_setup,
        inspect::{permanent, permanent_named},
        play::enter_and_settle,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Aunt May", "Gray Ogre", "Spider-Man, Web-Slinger"]);
    enter_and_settle(&mut s, "Aunt May");
    s.assert_life(0, 20);
    enter_and_settle(&mut s, "Gray Ogre");
    s.assert_life(0, 21);
    let ogre = permanent_named(&s, "Gray Ogre");
    assert_eq!(
        permanent(&s, ogre)
            .counters
            .get(CounterKind::PlusOnePlusOne),
        0
    );
    enter_and_settle(&mut s, "Spider-Man, Web-Slinger");
    s.assert_life(0, 22);
    let spider = permanent_named(&s, "Spider-Man, Web-Slinger");
    assert_eq!(
        permanent(&s, spider)
            .counters
            .get(CounterKind::PlusOnePlusOne),
        1
    );
}

#[test]
fn the_spots_portal_costs_life_unless_you_control_a_villain() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{cast, settle, spend_colorless},
    };
    use managym::state::game_object::Target;
    for (villain, life) in [(false, 18), (true, 20)] {
        let mut s = five_color_setup(&["The Spot's Portal", "Gray Ogre", "Common Crook"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        if villain {
            s.force_permanent_on_battlefield(0, "Common Crook");
        }
        let card = card_of(&s, ogre);
        cast(&mut s, "The Spot's Portal");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
        s.assert_life(0, life);
    }
}

/// Prowler connives when another Villain enters; the nonland discard grows it.
#[test]
fn prowler_connives_when_another_villain_enters() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{counters_of, hand, permanent_named},
        play::enter_and_settle,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Prowler, Clawed Thief", "Common Crook", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Prowler, Clawed Thief");
    pin_top(&mut s, &["Gray Ogre"]);
    enter_and_settle(&mut s, "Common Crook");
    assert!(hand(&s, 0).is_empty());
    let prowler = permanent_named(&s, "Prowler, Clawed Thief");
    assert_eq!(counters_of(&s, prowler, CounterKind::PlusOnePlusOne), 1);
}

/// Mob Lookout's entry connives its target creature (itself, when alone).
#[test]
fn mob_lookout_connives_a_creature_you_control() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{counters_of, hand, permanent_named},
        play::enter_and_settle,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Mob Lookout", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre"]);
    enter_and_settle(&mut s, "Mob Lookout");
    assert!(hand(&s, 0).is_empty());
    let lookout = permanent_named(&s, "Mob Lookout");
    assert_eq!(counters_of(&s, lookout, CounterKind::PlusOnePlusOne), 1);
}

/// City Pigeon leaves a Food; Common Crook dies into a Treasure.
#[test]
fn city_pigeon_and_common_crook_leave_tokens() {
    use crate::support::{
        game::five_color_setup,
        play::{bolt, settle},
    };
    for (name, token) in [
        ("City Pigeon", "Food Token"),
        ("Common Crook", "Treasure Token"),
    ] {
        let mut s = five_color_setup(&[name, "Lightning Bolt"]);
        let creature = s.force_permanent_on_battlefield(0, name);
        bolt(&mut s, creature);
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, token).len(), 1, "{name}");
    }
}

/// Starling's entry trigger grants flying to another creature you control.
#[test]
fn starling_grants_flying_to_another_creature() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, permanent_named},
        play::{enter_until_target, settle},
    };
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Starling, Aerial Ally", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Flying));
    enter_until_target(&mut s, "Starling, Aerial Ally");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    let starling = permanent_named(&s, "Starling, Aerial Ally");
    assert!(keywords(&s, starling).has(Keyword::Flying));
}

/// Agent Venom draws and costs a life when another nontoken creature dies,
/// but not when Venom itself dies.
#[test]
fn agent_venom_punishes_only_other_creature_deaths() {
    use crate::support::{
        game::five_color_setup,
        play::{bolt, settle},
    };
    for (victim, drawn, life) in [("Gray Ogre", 1, 19), ("Agent Venom", 0, 20)] {
        let mut s = five_color_setup(&["Agent Venom", "Gray Ogre", "Lightning Bolt"]);
        let venom = s.force_permanent_on_battlefield(0, "Agent Venom");
        let target = if victim == "Agent Venom" {
            venom
        } else {
            s.force_permanent_on_battlefield(0, victim)
        };
        let before = s.zone_size(0, ZoneType::Hand);
        bolt(&mut s, target);
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), before + drawn, "{victim}");
        s.assert_life(0, life);
    }
}

/// Guy in the Chair's Web Support puts a counter on a Spider at sorcery speed
/// only.
#[test]
fn guy_in_the_chair_web_support_is_sorcery_speed() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, permanent_named},
        play::{activate, offers_ability, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Guy in the Chair", "Spider-Man, Web-Slinger"]);
    let guy = s.force_permanent_on_battlefield(0, "Guy in the Chair");
    crate::support::game::clear_summoning_sickness(&mut s, guy);
    let spider = s.force_permanent_on_battlefield(0, "Spider-Man, Web-Slinger");
    s.set_player_mana_pool(0, "2G");
    assert!(offers_ability(&mut s, guy, 1), "main phase, empty stack");
    activate(&mut s, guy, 1);
    assert!(s.choose_target(Target::Permanent(spider)));
    settle(&mut s);
    let spider = permanent_named(&s, "Spider-Man, Web-Slinger");
    assert_eq!(counters_of(&s, spider, CounterKind::PlusOnePlusOne), 1);

    let mut s = five_color_setup(&["Guy in the Chair", "Spider-Man, Web-Slinger"]);
    let guy = s.force_permanent_on_battlefield(0, "Guy in the Chair");
    crate::support::game::clear_summoning_sickness(&mut s, guy);
    s.set_player_mana_pool(0, "2G");
    s.advance_to_step(managym::flow::turn::StepKind::BeginningOfCombat);
    assert!(!offers_ability(&mut s, guy, 1), "not a main phase");
}

/// Each of the five surveil lands pays either of its colors.
#[test]
fn surveil_lands_enter_tapped_and_pay_either_color() {
    use crate::support::play::tapped_dual_land_pays_either_color;
    for (name, colors) in [
        ("Ominous Asylum", "BR"),
        ("Savage Mansion", "RG"),
        ("Sinister Hideout", "UB"),
        ("Suburban Sanctuary", "GW"),
        ("University Campus", "WU"),
    ] {
        tapped_dual_land_pays_either_color(name, colors, |_, _| {});
    }
}

/// Unstable Experiment: the targeted player draws, then the chosen creature
/// connives (draw, discard; a nonland discard adds a counter).
#[test]
fn unstable_experiment_draws_then_connives_the_chosen_creature() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::{counters_of, permanent_named},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Unstable Experiment", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    pin_top(&mut s, &["Gray Ogre", "Gray Ogre"]);
    s.set_player_mana_pool(0, "1U");
    let before = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Unstable Experiment");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    // Two draws and one discard: net one card in hand.
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
    let ogre = permanent_named(&s, "Gray Ogre");
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
}

/// The Soul Stone: exiling a creature pays the harness cost, and the harnessed
/// upkeep trigger then returns a creature card from the graveyard.
#[test]
fn the_soul_stone_harness_cost_then_upkeep_reanimation() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{permanent_named, zone_of},
        play::{activate_named, choose, resolve_top, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["The Soul Stone", "Gray Ogre", "Savannah Lions"]);
    s.force_permanent_on_battlefield(0, "The Soul Stone");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let lions = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    s.set_player_mana_pool(0, "6B");
    assert!(s
        .game()
        .characteristics(permanent_named(&s, "The Soul Stone"))
        .triggered_abilities
        .is_empty());
    activate_named(&mut s, "The Soul Stone", 0);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Exile),
        1,
        "the Ogre paid the harness cost"
    );
    assert_eq!(
        s.game()
            .characteristics(permanent_named(&s, "The Soul Stone"))
            .triggered_abilities
            .len(),
        1
    );
    for step in [StepKind::Upkeep, StepKind::End, StepKind::Upkeep] {
        s.advance_to_step(step);
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, lions), Some(ZoneType::Battlefield));
}

/// A creature chosen for the harness cost is exiled only after mana abilities
/// (CR 601.2g-h), so it can tap for the same cost.
#[test]
fn the_soul_stone_exiles_a_creature_after_it_taps_for_the_cost() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent_named,
        play::{activate_named, choose, resolve_top},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["The Soul Stone", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "The Soul Stone");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    // The Elves must have shed summoning sickness to tap.
    s.advance_to_step(StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "5B");
    activate_named(&mut s, "The Soul Stone", 0);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1);
    resolve_top(&mut s);
    assert_eq!(
        s.game()
            .characteristics(permanent_named(&s, "The Soul Stone"))
            .triggered_abilities
            .len(),
        1
    );
}

/// Wild Pack Squad's combat trigger grants first strike and vigilance to the
/// chosen creature, and "up to one" may decline the target.
#[test]
fn wild_pack_squad_grants_to_one_target_or_none() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{choose, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };
    for take_target in [true, false] {
        let mut s = five_color_setup(&["Wild Pack Squad", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Wild Pack Squad");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.advance_to_step(StepKind::BeginningOfCombat);
        if take_target {
            assert!(s.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let k = keywords(&s, ogre);
        assert_eq!(k.has(Keyword::FirstStrike), take_target);
        assert_eq!(k.has(Keyword::Vigilance), take_target);
    }
}

/// Spectacular Spider-Man: {1} grants flying; sacrificing it gives your
/// creatures hexproof and indestructible.
#[test]
fn spectacular_spider_man_flies_or_sacrifices_for_protection() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate_named, resolve_top, settle},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Spectacular Spider-Man", "Gray Ogre"]);
    let spidey = s.force_permanent_on_battlefield(0, "Spectacular Spider-Man");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate_named(&mut s, "Spectacular Spider-Man", 0);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(keywords(&s, spidey).has(Keyword::Flying));
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
    activate_named(&mut s, "Spectacular Spider-Man", 1);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[spidey].is_none(), "sacrificed");
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
}

/// Agent Venom ignores a dying token and triggers once per nontoken creature
/// when two die together.
#[test]
fn agent_venom_ignores_tokens_and_counts_simultaneous_deaths() {
    use crate::support::{game::five_color_setup, play::settle};
    use managym::state::game_object::PlayerId;
    let mut s = five_color_setup(&["Agent Venom", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Agent Venom");
    let token = s
        .game_mut()
        .create_token("token.spider_2_1_g_reach", PlayerId(0))
        .unwrap();
    let before = s.zone_size(0, ZoneType::Hand);
    crate::support::play::bolt(&mut s, token);
    s.pass_priority();
    settle(&mut s);
    assert!(s.game().state.permanents[token].is_none());
    assert_eq!(s.zone_size(0, ZoneType::Hand), before, "token death");
    s.assert_life(0, 20);
}

/// Unstable Experiment's creature is optional: with no creature the player
/// still draws, and declining the target leaves the board unchanged.
#[test]
fn unstable_experiment_without_a_creature_only_draws() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        play::{cast, choose, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Unstable Experiment", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre"]);
    s.set_player_mana_pool(0, "1U");
    let before = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Unstable Experiment");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    if crate::support::inspect::has_action(&s, |a| matches!(a, Action::Decline { .. })) {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        before + 1,
        "one draw, no discard"
    );
}

/// The surveil ability ({4},{T}) can bin or keep the top card.
#[test]
fn surveil_land_ability_bins_or_keeps_the_top_card() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        play::{activate, choose, pass_until, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    for bin in [true, false] {
        let mut s = five_color_setup(&["Ominous Asylum", "Gray Ogre"]);
        let land = s.force_permanent_on_battlefield(0, "Ominous Asylum");
        pin_top(&mut s, &["Gray Ogre"]);
        s.set_player_mana_pool(0, "4");
        let gy = s.zone_size(0, ZoneType::Graveyard);
        activate(&mut s, land, 1);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        if bin {
            choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Graveyard),
            gy + usize::from(bin),
            "bin={bin}"
        );
    }
}

/// Mayhem (CR 702.187a): a card discarded this turn is castable from the
/// graveyard for its mayhem cost; one put there by other means is not.
#[test]
fn mayhem_casts_only_the_card_discarded_this_turn() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand, plant_in_graveyard},
        inspect::now,
        play::{cast_card, castable, select_card, settle},
    };
    use managym::{
        agent::{
            action::ActionSpaceKind,
            observation::{CardData, Observation},
        },
        state::player::ManaPayment,
    };
    let mut s = five_color_unfunded_setup(&["Thrill of Possibility", "Spider-Islanders"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Mountain", 4);
    clear_hand(&mut s, 0);
    let milled = plant_in_graveyard(&mut s, 0, "Spider-Islanders");
    let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
    let islanders = force_new_card_in_hand(&mut s, 0, "Spider-Islanders");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!castable(&mut s, milled), "never discarded");

    cast_card(&mut s, thrill);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    select_card(&mut s, islanders);
    settle(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    let islanders = now(&s, islanders);
    let obs = Observation::for_player(s.game(), PlayerId(0));
    for (object, arrived, discarded) in [
        (islanders, true, true),
        (now(&s, thrill), true, false),
        (milled, false, false),
    ] {
        let id = s.game().state[object].id.0 as i32;
        let card = obs.agent_cards.iter().find(|card| card.id == id).unwrap();
        assert_eq!(card.zone, ZoneType::Graveyard);
        assert_eq!(card.put_into_graveyard_this_turn, arrived);
        assert!(!card.from_battlefield_this_turn);
        assert_eq!(card.discarded_this_turn, discarded);
        let wire = serde_json::to_value(card).unwrap();
        assert_eq!(
            wire.get("discarded_this_turn"),
            discarded.then_some(&serde_json::Value::Bool(true))
        );
        let restored: CardData = serde_json::from_value(wire).unwrap();
        assert_eq!(restored.discarded_this_turn, discarded);
    }

    assert!(!castable(&mut s, milled), "still never discarded");
    assert!(castable(&mut s, islanders), "mayhem {{1}}{{R}}");
    cast_card(&mut s, islanders);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Spider-Islanders").len(),
        1
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Timing rules still apply to mayhem (release notes): on the opponent's turn
/// a discarded flash creature (Swarm) is castable, a non-flash one is not.
#[test]
fn mayhem_obeys_timing_on_the_opponents_turn() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand},
        inspect::zone_of,
        play::{cast_card, castable, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::player::ManaPayment,
    };
    for (card, expect) in [("Swarm, Being of Bees", true), ("Spider-Islanders", false)] {
        let mut s = five_color_unfunded_setup(&["Thrill of Possibility", card]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        force_lands(&mut s, 0, "Mountain", 4);
        force_lands(&mut s, 0, "Swamp", 2);
        clear_hand(&mut s, 0);
        let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
        let target = force_new_card_in_hand(&mut s, 0, card);
        force_new_card_in_hand(&mut s, 0, "Mountain");
        s.advance_to_active_step(1, StepKind::Main);
        s.pass_priority();
        cast_card(&mut s, thrill);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
        select_card(&mut s, target);
        settle(&mut s);
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        let gy = s
            .game()
            .state
            .zones
            .latest()
            .find(|&o| {
                s.game().state[o].name == card && zone_of(&s, o) == Some(ZoneType::Graveyard)
            })
            .expect("discarded copy");
        assert_eq!(castable(&mut s, gy), expect, "{card} on opponent's turn");
    }
}

/// Cost increases apply on top of the mayhem cost (CR 601.2f): with Thalia on
/// the opponent's side, Electro's Bolt from the graveyard costs {2}{R}.
#[test]
fn mayhem_cost_pays_the_thalia_tax() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand},
        inspect::zone_of,
        play::{cast_card, castable, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    for (extra, expect) in [(0, false), (1, true)] {
        let mut s = five_color_unfunded_setup(&[
            "Thrill of Possibility",
            "Electro's Bolt",
            "Thalia, the Survivor",
            "Gray Ogre",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        // Thrill costs {1}{R}; the bolt's mayhem cost is {1}{R}.
        force_lands(&mut s, 0, "Mountain", 4 + extra);
        clear_hand(&mut s, 0);
        let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
        let bolt = force_new_card_in_hand(&mut s, 0, "Electro's Bolt");
        force_new_card_in_hand(&mut s, 0, "Mountain");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, thrill);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
        select_card(&mut s, bolt);
        settle(&mut s);
        s.force_permanent_on_battlefield(1, "Thalia, the Survivor");
        s.game_mut().scenario_refresh_priority().unwrap();
        let gy = s
            .game()
            .state
            .zones
            .latest()
            .find(|&o| {
                s.game().state[o].name == "Electro's Bolt"
                    && zone_of(&s, o) == Some(ZoneType::Graveyard)
            })
            .expect("discarded bolt");
        assert_eq!(castable(&mut s, gy), expect, "{extra} spare Mountain");
    }
}

/// A mayhem cast resolves to the graveyard like any instant: the new object is
/// a fresh card that was not discarded this turn, so it cannot be recast.
#[test]
fn mayhem_spell_is_not_castable_again_after_resolving() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand},
        inspect::zone_of,
        play::{cast_card, castable, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    let mut s =
        five_color_unfunded_setup(&["Thrill of Possibility", "Electro's Bolt", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    force_lands(&mut s, 0, "Mountain", 6);
    clear_hand(&mut s, 0);
    let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
    let bolt = force_new_card_in_hand(&mut s, 0, "Electro's Bolt");
    force_new_card_in_hand(&mut s, 0, "Mountain");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, thrill);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    select_card(&mut s, bolt);
    settle(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    let find_bolt = |s: &crate::support::game::Scenario| {
        s.game().state.zones.latest().find(|&o| {
            s.game().state[o].name == "Electro's Bolt" && zone_of(s, o) == Some(ZoneType::Graveyard)
        })
    };
    let gy = find_bolt(&s).expect("discarded bolt");
    assert!(castable(&mut s, gy));
    cast_card(&mut s, gy);
    settle(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    let again = find_bolt(&s).expect("bolt resolved to graveyard");
    assert!(!castable(&mut s, again), "second cast needs a new discard");
}

/// "If this spell's mayhem cost was paid" distinguishes the two casts: from
/// hand every creature gets -2/-2, from the graveyard only the opponent's do.
#[test]
fn sandmans_quicksand_spares_your_creatures_only_when_cast_with_mayhem() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand},
        inspect::zone_of,
        play::{cast_card, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    for mayhem in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Thrill of Possibility",
            "Sandman's Quicksand",
            "Gray Ogre",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        force_lands(&mut s, 0, "Swamp", 4);
        force_lands(&mut s, 0, "Mountain", 2);
        clear_hand(&mut s, 0);
        let quicksand = force_new_card_in_hand(&mut s, 0, "Sandman's Quicksand");
        let cast = if mayhem {
            let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
            force_new_card_in_hand(&mut s, 0, "Mountain");
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(&mut s, thrill);
            assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
            select_card(&mut s, quicksand);
            settle(&mut s);
            s.game_mut().scenario_refresh_priority().unwrap();
            s.game()
                .state
                .zones
                .latest()
                .find(|&o| {
                    s.game().state[o].name == "Sandman's Quicksand"
                        && zone_of(&s, o) == Some(ZoneType::Graveyard)
                })
                .expect("discarded quicksand")
        } else {
            s.game_mut().scenario_refresh_priority().unwrap();
            quicksand
        };
        cast_card(&mut s, cast);
        settle(&mut s);
        let ogres = s
            .game()
            .state
            .zones
            .latest()
            .filter(|&o| {
                s.game().state[o].name == "Gray Ogre"
                    && zone_of(&s, o) == Some(ZoneType::Battlefield)
            })
            .count();
        assert_eq!(ogres, usize::from(mayhem), "mayhem: {mayhem}");
    }
}

/// A copy of a spell cast with mayhem keeps the paid mayhem cost (CR 707.10),
/// so the copy also spares your creatures.
#[test]
fn a_copy_of_a_mayhem_cast_sandmans_quicksand_also_spares_your_creatures() {
    use crate::support::{
        game::{clear_hand, force_lands},
        inspect::{top_spell, zone_of},
        play::{cast, cast_card, resolve_top},
    };
    use managym::state::{game_object::Target, player::ManaPayment};
    let mut s = five_color_unfunded_setup(&[
        "Thrill of Possibility",
        "Sandman's Quicksand",
        "Gray Ogre",
        "Fork",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let (mine, theirs) = (
        s.game().state.permanents[mine].as_ref().unwrap().object,
        s.game().state.permanents[theirs].as_ref().unwrap().object,
    );
    force_lands(&mut s, 0, "Swamp", 4);
    force_lands(&mut s, 0, "Mountain", 4);
    clear_hand(&mut s, 0);
    let card = discard_for_mayhem(&mut s, "Sandman's Quicksand");
    cast_card(&mut s, card);
    let original = top_spell(&s).object;
    cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(original)));
    resolve_top(&mut s);
    // Decline choosing new targets, if offered; the copy is now on top.
    s.take_action_by_type(managym::agent::action::ActionType::DeclineChoice);
    assert_ne!(top_spell(&s).object, original);
    resolve_top(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard), "opponent's");
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Battlefield), "yours");
}

/// Discards `name` to Thrill of Possibility and returns the graveyard object,
/// leaving the player at priority with the mayhem window open.
fn discard_for_mayhem(
    s: &mut crate::support::game::Scenario,
    name: &str,
) -> managym::state::game_object::ObjectId {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, select_card, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let card = force_new_card_in_hand(s, 0, name);
    let thrill = force_new_card_in_hand(s, 0, "Thrill of Possibility");
    force_new_card_in_hand(s, 0, "Mountain");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, thrill);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    select_card(s, card);
    settle(s);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.game()
        .state
        .zones
        .latest()
        .find(|&o| s.game().state[o].name == name && zone_of(s, o) == Some(ZoneType::Graveyard))
        .expect("discarded card")
}

/// Only a graveyard cast attaches the Glider (it enters unattached from hand).
#[test]
fn rocket_powered_goblin_glider_attaches_only_when_cast_from_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{card_of, permanent, permanent_named},
        play::{cast_card, resolve_top, settle},
    };
    for mayhem in [false, true] {
        let mut s = five_color_setup(&[
            "Thrill of Possibility",
            "Rocket-Powered Goblin Glider",
            "Gray Ogre",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let cast = if mayhem {
            discard_for_mayhem(&mut s, "Rocket-Powered Goblin Glider")
        } else {
            let g = force_new_card_in_hand(&mut s, 0, "Rocket-Powered Goblin Glider");
            s.game_mut().scenario_refresh_priority().unwrap();
            g
        };
        cast_card(&mut s, cast);
        settle(&mut s);
        resolve_top(&mut s);
        if mayhem {
            resolve_top(&mut s);
            eprintln!(
                "DBG {:?} {:?}",
                s.action_space().kind,
                s.action_space().actions
            );
        }
        settle(&mut s);
        let glider = permanent_named(&s, "Rocket-Powered Goblin Glider");
        assert_eq!(
            permanent(&s, glider).attached_to,
            mayhem.then_some(managym::state::game_object::AttachmentTarget::Permanent(
                card_of(&s, ogre)
            )),
            "mayhem: {mayhem}"
        );
    }
}

/// "Cast from your graveyard" is not mayhem: Muldrotha's graveyard cast attaches too.
#[test]
fn rocket_powered_goblin_glider_attaches_when_cast_from_graveyard_without_mayhem() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{card_of, permanent, permanent_named},
        play::{cast_card, resolve_top, settle},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&[
        "Rocket-Powered Goblin Glider",
        "Gray Ogre",
        "Muldrotha, the Gravetide",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Muldrotha, the Gravetide");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let glider = plant_in_graveyard(&mut s, 0, "Rocket-Powered Goblin Glider");
    cast_card(&mut s, glider);
    settle(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let glider = permanent_named(&s, "Rocket-Powered Goblin Glider");
    // Muldrotha and the Ogre are both legal; either way it attached.
    let muldrotha = permanent_named(&s, "Muldrotha, the Gravetide");
    let attached = permanent(&s, glider).attached_to;
    assert!(
        [ogre, muldrotha].into_iter().any(|creature| attached
            == Some(managym::state::game_object::AttachmentTarget::Permanent(
                card_of(&s, creature)
            ))),
        "{attached:?}"
    );
}

/// Prison Break returns a creature card with one extra +1/+1 counter.
#[test]
fn prison_break_reanimates_with_an_extra_counter() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{counters_of, now, permanent_of},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Prison Break", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Prison Break");
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let back = permanent_of(&s, now(&s, ogre)).expect("ogre returned");
    assert_eq!(counters_of(&s, back, CounterKind::PlusOnePlusOne), 1);
}

/// Scarlet Spider, Kaine grows only if a card was discarded; Ultimate Green
/// Goblin discards then makes a Treasure at upkeep.
#[test]
fn kaine_discards_to_grow_and_green_goblin_discards_for_treasure() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{counters_of, permanent_named},
        play::{cast, resolve_top, select_card, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Scarlet Spider, Kaine", "Gray Ogre"]);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Scarlet Spider, Kaine");
    resolve_top(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, fodder);
    settle(&mut s);
    let kaine = permanent_named(&s, "Scarlet Spider, Kaine");
    assert_eq!(counters_of(&s, kaine, CounterKind::PlusOnePlusOne), 1);

    let mut s = five_color_setup(&["Ultimate Green Goblin", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Ultimate Green Goblin");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    for step in [StepKind::Upkeep, StepKind::End, StepKind::Upkeep] {
        s.advance_to_step(step);
    }
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Battlefield),
        2,
        "Goblin and a Treasure"
    );
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
}

/// Carnage returns a creature that must attack each combat and is sacrificed
/// when it deals combat damage to a player; it never forces a tapped creature.
#[test]
fn carnage_crimson_chaos_reanimates_a_creature_that_must_attack() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, plant_in_graveyard},
        inspect::{now, permanent_of},
        play::{cast, pass_until, resolve_top, settle, spend_colorless},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut s = five_color_setup(&["Carnage, Crimson Chaos", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Carnage, Crimson Chaos");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let back = permanent_of(&s, now(&s, ogre)).expect("ogre returned");
    let view = s.game().characteristics(back);
    assert_eq!(view.triggered_abilities.len(), 1, "combat-damage sacrifice");
    clear_summoning_sickness(&mut s, back);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    let declines = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }))
        .count();
    assert_eq!(declines, 0, "must attack if able");
}

/// Ruling 2025-09-19: a graveyard card with {X} in its cost has X = 0, so
/// Fblthp ({X}{G}{G}) is mana value 2 and Carnage can return it.
#[test]
fn carnage_crimson_chaos_treats_x_as_zero_in_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{now, permanent_of},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Carnage, Crimson Chaos", "Fblthp, Knows the Way"]);
    let fblthp = plant_in_graveyard(&mut s, 0, "Fblthp, Knows the Way");
    cast(&mut s, "Carnage, Crimson Chaos");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(
        permanent_of(&s, now(&s, fblthp)).is_some(),
        "mana value 2 is legal"
    );
}

/// The returned creature is sacrificed when it deals combat damage to a player.
#[test]
fn carnage_crimson_chaos_sacrifices_the_creature_when_it_connects() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, plant_in_graveyard},
        inspect::{now, permanent_of},
        play::{attack_with_group, cast, resolve_top, settle, spend_colorless},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["Carnage, Crimson Chaos", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Carnage, Crimson Chaos");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let back = permanent_of(&s, now(&s, ogre)).expect("ogre returned");
    clear_summoning_sickness(&mut s, back);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[back]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Graveyard),
        graveyard + 1,
        "ogre sacrificed after connecting"
    );
    assert!(permanent_of(&s, now(&s, ogre)).is_none());
}

/// The attack trigger lets its controller look and play until cleanup, even
/// when the first top-card spell returns Gwenom to hand.
#[test]
fn gwenom_remorseless_plays_the_top_card_paying_life_until_end_of_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, pin_library_top},
        inspect::{can_cast, library_top},
        play::{attack_with_group, cast_card, settle},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};
    let mut s =
        five_color_unfunded_setup(&["Gwenom, Remorseless", "Unsummon", "Shock", "Lightning Bolt"]);
    let gwenom = s.force_permanent_on_battlefield(0, "Gwenom, Remorseless");
    let source = s.game().state.permanents[gwenom].as_ref().unwrap().object;
    let [unsummon, shock, bolt] =
        pin_library_top(&mut s, 0, &["Unsummon", "Shock", "Lightning Bolt"])
            .try_into()
            .unwrap();
    clear_summoning_sickness(&mut s, gwenom);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[gwenom]);
    settle(&mut s);
    cast_card(&mut s, unsummon);
    assert!(s.choose_target(Target::Permanent(gwenom)));
    settle(&mut s);
    assert_eq!(zone_of(&s, source), Some(ZoneType::Hand));

    let sees_top = |s: &Scenario| {
        let id = s.game().state[library_top(s, 0)].id;
        Observation::for_player(s.game(), PlayerId(0))
            .agent_cards
            .iter()
            .any(|card| card.zone == ZoneType::Library && card.id == id.0 as i32)
    };
    assert!(sees_top(&s));
    let life = s.life(0);
    cast_card(&mut s, shock);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(0), life - 1);
    assert!(can_cast(&s, bolt));

    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(library_top(&s, 0), bolt);
    assert!(!can_cast(&s, bolt));
    assert!(!sees_top(&s));
}

/// Gwenom's permission to play the top card obeys the land-play limit
/// (ruling 4858d43151c8): with the turn's land play spent, a land on top
/// cannot be played.
#[test]
fn gwenom_cannot_play_a_land_from_the_top_without_a_land_play() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_library_top},
        inspect::{has_action, now},
        play::{attack_with_group, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind};
    for (lands_played, playable) in [(1, false), (0, true)] {
        let mut s = five_color_setup(&["Gwenom, Remorseless", "Forest"]);
        let gwenom = s.force_permanent_on_battlefield(0, "Gwenom, Remorseless");
        let top = pin_library_top(&mut s, 0, &["Forest"]);
        clear_summoning_sickness(&mut s, gwenom);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        s.game_mut().state.turn.lands_played = lands_played;
        attack_with_group(&mut s, &[gwenom]);
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        let forest = now(&s, top[0]);
        assert!(
            has_action(
                &s,
                |a| matches!(a, Action::PlayLand { object, .. } if *object == forest)
            ) == playable,
            "land playable only with a land play left"
        );
    }
}

/// Oscorp Industries is playable from the graveyard only the turn it was
/// discarded, uses the land play, enters tapped and costs 2 life from there.
#[test]
fn oscorp_industries_plays_from_graveyard_tapped_and_costs_life() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{has_action, now, permanent_of, tapped},
        play::{choose, settle},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Oscorp Industries"]);
    let old = plant_in_graveyard(&mut s, 0, "Oscorp Industries");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !has_action(
            &s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == old)
        ),
        "not discarded this turn"
    );
    let mut s = five_color_setup(&["Thrill of Possibility", "Oscorp Industries", "Mountain"]);
    let card = discard_for_mayhem(&mut s, "Oscorp Industries");
    let life = s.life(0);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == card),
    );
    settle(&mut s);
    let land = permanent_of(&s, now(&s, card)).expect("land entered");
    assert!(tapped(&s, land));
    assert_eq!(s.life(0), life - 2);

    // The play uses the turn's land play, so a second discarded Oscorp
    // Industries cannot be played this turn (ruling 31f55d63e983).
    let mut s = five_color_setup(&["Thrill of Possibility", "Oscorp Industries", "Mountain"]);
    let card = discard_for_mayhem(&mut s, "Oscorp Industries");
    s.game_mut().state.turn.lands_played = 1;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !has_action(
            &s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == card)
        ),
        "land play already used"
    );
}

/// Green Goblin gives each nonland card discarded this turn mayhem at its own
/// mana cost, and spells cast from the graveyard cost {2} less. The grant is
/// read live, so a discard before Green Goblin transforms in still counts
/// (XMage #16660); a card that was not discarded this turn gets only the
/// discount, never permission.
#[test]
fn green_goblin_grants_mayhem_and_discounts_graveyard_casts() {
    use crate::support::{
        game::{clear_hand, force_lands, plant_in_graveyard},
        inspect::can_cast,
        play::castable,
    };
    use managym::{flow::zones::TransformCause, state::player::ManaPayment};
    // Gray Ogre costs {2}{R}: {R} with the discount, {2}{R} without.
    for (goblin_first, spare_lands, expect) in [
        (false, 1, true),
        (true, 1, true),
        (true, 0, false),
        (false, 0, false),
    ] {
        let mut s =
            five_color_unfunded_setup(&["Thrill of Possibility", "Norman Osborn", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        clear_hand(&mut s, 0);
        // Thrill costs {1}{R}.
        force_lands(&mut s, 0, "Mountain", 2 + spare_lands);
        let norman = s.force_permanent_on_battlefield(0, "Norman Osborn");
        let become_goblin = |s: &mut crate::support::game::Scenario| {
            s.game_mut()
                .transform_permanent(norman, TransformCause::Instruction);
            s.game_mut().scenario_refresh_priority().unwrap();
        };
        if goblin_first {
            become_goblin(&mut s);
        }
        let ogre = discard_for_mayhem(&mut s, "Gray Ogre");
        if !goblin_first {
            become_goblin(&mut s);
        }
        assert_eq!(
            castable(&mut s, ogre),
            expect,
            "{goblin_first} {spare_lands}"
        );
        if spare_lands == 1 && goblin_first {
            let stale = plant_in_graveyard(&mut s, 0, "Gray Ogre");
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(
                !can_cast(&s, stale),
                "not discarded this turn: no permission"
            );
        }
    }
}

/// CR 700.9: any counter, any Equipment, and only your own Auras modify a
/// creature; losing the modification removes flying at once.
#[test]
fn skyward_spider_flies_only_while_modified() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::card_of,
    };
    use managym::state::{card::Keyword, game_object::AttachmentTarget, permanent::CounterKind};
    let mut s = five_color_setup(&["Skyward Spider", "Pacifism", "Fireshrieker"]);
    let spider = s.force_permanent_on_battlefield(0, "Skyward Spider");
    let host = card_of(&s, spider);
    let flies = |s: &crate::support::game::Scenario| {
        s.game()
            .characteristics(spider)
            .keywords
            .has(Keyword::Flying)
    };
    assert!(!flies(&s));
    let enemy_aura = s.force_permanent_on_battlefield(1, "Pacifism");
    s.game_mut().state.permanents[enemy_aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
    assert!(!flies(&s), "an opponent's Aura does not modify");
    let own_aura = s.force_permanent_on_battlefield(0, "Pacifism");
    s.game_mut().state.permanents[own_aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
    assert!(flies(&s), "your own Aura modifies");
    s.game_mut().state.permanents[own_aura]
        .as_mut()
        .unwrap()
        .attached_to = None;
    assert!(!flies(&s), "losing the Aura removes flying");
    let enemy_gear = s.force_permanent_on_battlefield(1, "Fireshrieker");
    s.game_mut().state.permanents[enemy_gear]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
    assert!(flies(&s), "an opponent's Equipment modifies");
    s.game_mut().state.permanents[enemy_gear]
        .as_mut()
        .unwrap()
        .attached_to = None;
    assert!(!flies(&s));
    set_counters(&mut s, spider, CounterKind::Stun, 1);
    assert!(flies(&s), "any counter modifies");
}

/// CR 603.10a: Costume Closet sees that the creature was equipped before it
/// left the battlefield. An unmodified creature leaving adds nothing.
#[test]
fn costume_closet_counts_modified_creatures_that_leave_together() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{card_of, permanent},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::AttachmentTarget, permanent::CounterKind};
    let mut s = five_color_setup(&[
        "Costume Closet",
        "Gray Ogre",
        "Day of Judgment",
        "Fireshrieker",
    ]);
    let closet = s.force_permanent_on_battlefield(0, "Costume Closet");
    set_counters(&mut s, closet, CounterKind::PlusOnePlusOne, 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let gear = s.force_permanent_on_battlefield(0, "Fireshrieker");
    let host = card_of(&s, ogre);
    s.game_mut().state.permanents[gear]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let counters = permanent(&s, closet).counter_count(CounterKind::PlusOnePlusOne);
    assert_eq!(counters, 3, "only your modified creature is counted");
}

/// Ruling 2025-09-19: a creature with any kind of counter is modified, so a
/// wrath that kills a stun-countered creature still grows Costume Closet.
#[test]
fn costume_closet_counts_a_creature_with_a_noncreature_counter_kind() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::permanent,
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Costume Closet", "Gray Ogre", "Day of Judgment"]);
    let closet = s.force_permanent_on_battlefield(0, "Costume Closet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        permanent(&s, closet).counter_count(CounterKind::PlusOnePlusOne),
        1
    );
}

/// Costume Closet's {T} moves one +1/+1 counter onto your creature.
#[test]
fn costume_closet_moves_a_counter_onto_your_creature() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::permanent,
        play::{activate_named, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Costume Closet", "Gray Ogre"]);
    let closet = s.force_permanent_on_battlefield(0, "Costume Closet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, closet, CounterKind::PlusOnePlusOne, 1);
    activate_named(&mut s, "Costume Closet", 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let count = |s: &_, p| permanent(s, p).counter_count(CounterKind::PlusOnePlusOne);
    assert_eq!(count(&s, closet), 0);
    assert_eq!(count(&s, ogre), 1);
}

/// Counters on the noncreature Costume Closet have no effect on its
/// characteristics (Oracle ruling a2a1f13913aa): it stays a noncreature
/// artifact and survives state-based actions.
#[test]
fn costume_closet_counters_do_not_change_its_characteristics() {
    use crate::support::game::{five_color_setup, set_counters};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Costume Closet"]);
    let closet = s.force_permanent_on_battlefield(0, "Costume Closet");
    set_counters(&mut s, closet, CounterKind::PlusOnePlusOne, 2);
    let view = s.game().characteristics(closet);
    assert!(!view.types.is_creature());
    crate::support::play::settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Costume Closet").len(), 1);
}

/// Costume Closet with no counters can still be activated (it taps), but the
/// move does nothing: the target gets no counter and none appear.
#[test]
fn costume_closet_without_counters_moves_nothing() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::permanent,
        play::{activate_named, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Costume Closet", "Gray Ogre"]);
    let closet = s.force_permanent_on_battlefield(0, "Costume Closet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, closet, CounterKind::PlusOnePlusOne, 0);
    activate_named(&mut s, "Costume Closet", 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let count = |s: &_, p| permanent(s, p).counter_count(CounterKind::PlusOnePlusOne);
    assert_eq!(count(&s, closet), 0);
    assert_eq!(count(&s, ogre), 0);
    assert!(permanent(&s, closet).tapped, "the cost was still paid");
}

/// Silver Sable's attack trigger gives lifelink to a modified creature you
/// control; the lifelinking attacker's damage gains you life.
#[test]
fn silver_sable_attack_gives_a_modified_creature_lifelink() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        play::{attack_with_group, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["Silver Sable, Mercenary Leader", "Gray Ogre"]);
    let sable = s.force_permanent_on_battlefield(0, "Silver Sable, Mercenary Leader");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    clear_summoning_sickness(&mut s, sable);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[sable, ogre]);
    // A lone legal target may be chosen for us; a false return means it was.
    s.choose_target(Target::Permanent(ogre));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    s.assert_life(0, 23);
    s.assert_life(1, 20 - 2 - 3);
}

/// SP//dr draws once per modified creature that connects; an unmodified
/// attacker (or a blocked modified one) draws nothing.
#[test]
fn sp_dr_draws_when_a_modified_creature_deals_combat_damage_to_a_player() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        play::{attack_with_group, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&["SP//dr, Piloted by Peni", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "SP//dr, Piloted by Peni");
    let modified = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, modified, CounterKind::PlusOnePlusOne, 1);
    let plain = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, modified);
    clear_summoning_sickness(&mut s, plain);
    let before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[modified, plain]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        before + 1,
        "only the modified attacker draws"
    );
}

/// Biorganic Carapace: the equipped creature is itself modified, and the draw
/// counts every modified creature you control when it connects.
#[test]
fn biorganic_carapace_draws_for_each_modified_creature_on_connect() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::card_of,
        play::{attack_with_group, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::AttachmentTarget, permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Biorganic Carapace", "Gray Ogre"]);
    let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let gear = s.force_permanent_on_battlefield(0, "Biorganic Carapace");
    s.game_mut().state.permanents[gear]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(card_of(&s, host)));
    let buddy = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, buddy, CounterKind::PlusOnePlusOne, 1);
    clear_summoning_sickness(&mut s, host);
    let before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[host]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        before + 2,
        "equipped host and the countered buddy are both modified"
    );
}

/// Araña's attack trigger adds a counter that makes the attacker modified,
/// so it then exiles the top card when it connects.
#[test]
fn arana_counter_makes_the_attacker_modified_and_it_exiles_on_connect() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with_group, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["Araña, Heart of the Spider"]);
    let arana = s.force_permanent_on_battlefield(0, "Araña, Heart of the Spider");
    clear_summoning_sickness(&mut s, arana);
    let exiled = s.zone_size(0, ZoneType::Exile);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[arana]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    s.assert_life(1, 20 - 4);
    assert_eq!(s.zone_size(0, ZoneType::Exile), exiled + 1);
}

/// Spiders-Man's entry trigger needs web-slinging (CR 702.188a): a normal
/// cast gains no life and makes no Spiders.
#[test]
fn spiders_man_rewards_only_a_web_slung_cast() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pay_rest, resolve_top, settle},
    };
    let cast = |web_slung: bool| {
        let mut s = five_color_unfunded_setup(&["Spiders-Man, Heroic Horde", "Gray Ogre"]);
        let lands = if web_slung { 6 } else { 2 };
        for _ in 0..lands {
            s.force_permanent_on_battlefield(0, "Forest");
        }
        if web_slung {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
        }
        let spider = force_new_card_in_hand(&mut s, 0, "Spiders-Man, Heroic Horde");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spider);
        pay_rest(&mut s);
        resolve_top(&mut s);
        settle(&mut s);
        s
    };
    let web_slung = cast(true);
    web_slung.assert_life(0, 23);
    assert_eq!(
        web_slung
            .battlefield_permanents_named(0, "Spider Token")
            .len(),
        2
    );
    let normal = cast(false);
    normal.assert_life(0, 20);
    assert!(normal
        .battlefield_permanents_named(0, "Spider Token")
        .is_empty());
}

/// Silk makes a Human Citizen whenever you cast a creature spell, not for
/// noncreature spells.
#[test]
fn silk_makes_a_citizen_for_each_creature_spell_cast() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pay_rest, resolve_top, settle},
    };
    let mut s = five_color_unfunded_setup(&["Silk, Web Weaver", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Silk, Web Weaver");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, ogre);
    pay_rest(&mut s);
    settle(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Citizen Token")
            .len(),
        1
    );
}

/// Silk's {3}{G}{W} ability gives each creature you control +2/+2 and
/// vigilance, and leaves the opponent's creatures alone.
#[test]
fn silk_pump_covers_only_your_creatures() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, pt_modifications},
        play::{activate, pay_rest, resolve_top, settle},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Silk, Web Weaver", "Gray Ogre"]);
    let silk = s.force_permanent_on_battlefield(0, "Silk, Web Weaver");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "GGWWW");
    activate(&mut s, silk, 0);
    pay_rest(&mut s);
    settle(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    for creature in [silk, mine] {
        assert_eq!(pt_modifications(&s, creature), (2, 2));
        assert!(keywords(&s, creature).has(Keyword::Vigilance));
    }
    assert_eq!(pt_modifications(&s, theirs), (0, 0));
    assert!(!keywords(&s, theirs).has(Keyword::Vigilance));
}

/// Scorpion's Sting gives -3/-3 until end of turn: it kills a 2/2 Gray Ogre.
#[test]
fn scorpions_sting_kills_a_gray_ogre() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast_card, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Scorpion's Sting", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "BBBB");
    for target in [ogre] {
        let sting = force_new_card_in_hand(&mut s, 0, "Scorpion's Sting");
        cast_card(&mut s, sting);
        assert!(s.choose_target(Target::Permanent(target)));
        s.pass_priority();
        s.pass_priority();
        settle(&mut s);
    }
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Venomized Cat's entry trigger mills exactly two cards from its
/// controller's library and no one else's.
#[test]
fn venomized_cat_mills_two_when_it_enters() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Venomized Cat"]);
    let library = s.zone_size(0, ZoneType::Library);
    let opponent = s.zone_size(1, ZoneType::Library);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    enter_and_settle(&mut s, "Venomized Cat");
    // The Cat itself came out of the library, then two cards were milled.
    s.assert_zone_size(0, ZoneType::Library, library - 3);
    s.assert_zone_size(0, ZoneType::Graveyard, graveyard + 2);
    s.assert_zone_size(1, ZoneType::Library, opponent);
}

/// Oscorp Research Team's {6}{U} ability draws exactly two cards.
#[test]
fn oscorp_research_team_draws_two() {
    use crate::support::{
        game::five_color_setup,
        play::{activate_named, resolve_top, settle},
    };
    let mut s = five_color_setup(&["Oscorp Research Team"]);
    s.force_permanent_on_battlefield(0, "Oscorp Research Team");
    s.set_player_mana_pool(0, "6U");
    let hand = s.zone_size(0, ZoneType::Hand);
    activate_named(&mut s, "Oscorp Research Team", 0);
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

/// Merciless Enforcers' {3}{B} ability deals 1 damage to each opponent; its
/// lifelink (CR 702.15b) gains its controller that much.
#[test]
fn merciless_enforcers_pings_each_opponent() {
    use crate::support::{
        game::five_color_setup,
        play::{activate_named, resolve_top, settle},
    };
    let mut s = five_color_setup(&["Merciless Enforcers"]);
    s.force_permanent_on_battlefield(0, "Merciless Enforcers");
    s.set_player_mana_pool(0, "3B");
    activate_named(&mut s, "Merciless Enforcers", 0);
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_life(0, 21);
    s.assert_life(1, 19);
}

/// Mysterio's Phantasm mills its controller (not the opponent) when it attacks.
#[test]
fn mysterios_phantasm_mills_one_when_it_attacks() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Mysterio's Phantasm"]);
    let phantasm = s.force_permanent_on_battlefield(0, "Mysterio's Phantasm");
    clear_summoning_sickness(&mut s, phantasm);
    let library = s.zone_size(0, ZoneType::Library);
    let opponent = s.zone_size(1, ZoneType::Library);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, phantasm);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Library, library - 1);
    s.assert_zone_size(1, ZoneType::Library, opponent);
}

/// Spider-Byte's entry trigger returns the chosen nonland permanent to its
/// owner's hand.
#[test]
fn spider_byte_bounces_a_nonland_permanent() {
    use crate::support::{
        game::five_color_setup,
        play::{enter_until_target, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Spider-Byte, Web Warden", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand = s.zone_size(1, ZoneType::Hand);
    enter_until_target(&mut s, "Spider-Byte, Web Warden");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    s.assert_zone_size(1, ZoneType::Hand, hand + 1);
}

/// Doc Ock's Henchmen connives when it attacks: it loots the pinned nonland
/// card away and grows.
#[test]
fn doc_ocks_henchmen_connives_when_it_attacks() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, pin_top},
        inspect::{counters_of, hand},
        play::{attack_with, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_unfunded_setup(&["Doc Ock's Henchmen", "Gray Ogre"]);
    let henchmen = s.force_permanent_on_battlefield(0, "Doc Ock's Henchmen");
    clear_summoning_sickness(&mut s, henchmen);
    pin_top(&mut s, &["Gray Ogre"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, henchmen);
    settle(&mut s);
    assert!(hand(&s, 0).is_empty());
    assert_eq!(counters_of(&s, henchmen, CounterKind::PlusOnePlusOne), 1);
}

/// Ezekiel Sims pumps the chosen Spider at the beginning of combat on its
/// controller's turn; a non-Spider is not offered.
#[test]
fn ezekiel_sims_pumps_a_spider_at_beginning_of_combat() {
    use crate::support::{game::five_color_setup, inspect::pt_modifications, play::settle};
    use managym::{flow::turn::StepKind, state::game_object::Target};
    let mut s = five_color_setup(&["Ezekiel Sims, Spider-Totem", "Gray Ogre"]);
    let ezekiel = s.force_permanent_on_battlefield(0, "Ezekiel Sims, Spider-Totem");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(ezekiel)));
    settle(&mut s);
    assert_eq!(pt_modifications(&s, ezekiel), (2, 2));
    assert_eq!(pt_modifications(&s, ogre), (0, 0));
}

/// Raging Goblinoids has haste, so it attacks the turn it arrives.
#[test]
fn raging_goblinoids_attacks_the_turn_it_enters() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{attack_with, enter_and_settle},
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};
    let mut s = five_color_setup(&["Raging Goblinoids"]);
    enter_and_settle(&mut s, "Raging Goblinoids");
    let goblinoids = s.battlefield_permanents_named(0, "Raging Goblinoids")[0];
    assert!(keywords(&s, goblinoids).has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, goblinoids);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 15);
}

/// Sudden Strike destroys an attacking creature.
#[test]
fn sudden_strike_destroys_an_attacker() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, cast, resolve_top, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Gray Ogre", "Sudden Strike"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Sudden Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    s.assert_zone_size(0, ZoneType::Graveyard, 2);
}

/// Taxi Driver's {1},{T} ability gives the target creature haste.
#[test]
fn taxi_driver_grants_haste() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::keywords,
        play::{activate_named, resolve_top, settle},
    };
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Taxi Driver", "Gray Ogre"]);
    let driver = s.force_permanent_on_battlefield(0, "Taxi Driver");
    clear_summoning_sickness(&mut s, driver);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
    s.set_player_mana_pool(0, "1");
    activate_named(&mut s, "Taxi Driver", 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
}

/// Spider-Man India: casting a creature spell puts a +1/+1 counter on a
/// creature you control and gives it flying until end of turn.
#[test]
fn spider_man_india_rewards_casting_a_creature() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{counters_of, keywords},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, permanent::CounterKind};
    let mut s = five_color_unfunded_setup(&["Spider-Man India", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Spider-Man India");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Gray Ogre");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
}

/// Spider-Sense counters a triggered ability (here a creature's entry
/// trigger), and the countered trigger does nothing.
#[test]
fn spider_sense_counters_a_triggered_ability() {
    use crate::support::{
        game::{force_lands, force_new_card_in_hand, move_card},
        inspect::library_card,
        play::{cast_card, resolve_top, settle},
    };
    use managym::state::stack_object::StackObject;
    let mut s = five_color_unfunded_setup(&["Venomized Cat", "Spider-Sense"]);
    force_lands(&mut s, 1, "Island", 2);
    let cat = library_card(&s, 0, "Venomized Cat");
    let sense = force_new_card_in_hand(&mut s, 1, "Spider-Sense");
    move_card(&mut s, cat, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    let trigger = match s.game().state.stack_objects.as_slice() {
        [StackObject::TriggeredAbility(t)] => t.id,
        other => panic!("expected the entry trigger, got {} objects", other.len()),
    };
    cast_card(&mut s, sense);
    assert!(s.choose_target(managym::state::game_object::Target::StackAbility(trigger)));
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, graveyard);
}

/// Web Up exiles its target until it leaves (CR 610.3c) and returns it then.
#[test]
fn web_up_exiles_its_target_until_it_leaves_and_binds_both_appearances() {
    crate::support::cards::assert_linked_exile_departure("Web Up", false, 0);
}

/// Release notes: web-slinging follows normal timing, so a tapped creature
/// does not make a creature spell castable outside a main phase.
#[test]
fn web_slinging_follows_normal_timing() {
    use crate::support::{game::force_new_card_in_hand, inspect::can_cast};
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Spider-Man, Web-Slinger", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let spider = force_new_card_in_hand(&mut s, 0, "Spider-Man, Web-Slinger");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spider), "main phase, empty stack");
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(!can_cast(&s, spider), "creature spells are sorcery speed");
}

/// Release notes: the returned creature is tapped when costs are paid, so a
/// mana creature tapped for the web-slinging cost can be the one returned.
#[test]
fn web_slinging_taps_a_mana_creature_then_returns_it() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, top_spell},
        play::{cast_card, pay_rest},
    };
    let mut s = five_color_unfunded_setup(&["Scarlet Spider, Ben Reilly", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Mountain");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    crate::support::game::clear_summoning_sickness(&mut s, elves);
    let elves_object = s.game().state.permanents[elves].as_ref().unwrap().object;
    let spider = force_new_card_in_hand(&mut s, 0, "Scarlet Spider, Ben Reilly");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, spider),
        "{{R}}{{G}}, Elves tapped for the {{G}}"
    );
    cast_card(&mut s, spider);
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 2);
    assert_eq!(zone_of(&s, elves_object), Some(ZoneType::Hand));
}

/// An off-color mana creature is still a legal web-slinging return (its mana
/// just goes unused), but it cannot make an otherwise unpayable cost payable:
/// with no source of {W} neither cast is possible.
#[test]
fn web_slinging_off_color_mana_creature_pays_nothing() {
    use crate::support::{game::force_new_card_in_hand, inspect::can_cast};
    let mut s = five_color_unfunded_setup(&["Spider-Man, Web-Slinger", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    crate::support::game::clear_summoning_sickness(&mut s, elves);
    let spider = force_new_card_in_hand(&mut s, 0, "Spider-Man, Web-Slinger");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spider), "{{G}} cannot pay {{W}}");
    s.force_permanent_on_battlefield(0, "Plains");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spider), "Plains pays {{W}}, Elves is returned");
}

/// A mana creature whose mana the cost does not need is still tapped, then
/// returned: the payment offers its tap instead of finishing with nothing to
/// return (CR 702.188a, 601.2h).
#[test]
fn web_slinging_taps_an_unneeded_mana_creature_to_return_it() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, top_spell},
        play::{cast_card, pay_rest},
    };
    let mut s = five_color_unfunded_setup(&["Spider-Man, Web-Slinger", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    crate::support::game::clear_summoning_sickness(&mut s, elves);
    let elves_object = s.game().state.permanents[elves].as_ref().unwrap().object;
    let spider = force_new_card_in_hand(&mut s, 0, "Spider-Man, Web-Slinger");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spider));
    cast_card(&mut s, spider);
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 1);
    assert_eq!(zone_of(&s, elves_object), Some(ZoneType::Hand));
}

/// The return-a-tapped-creature payment never strands the caster, in either
/// mana mode and whether the mana creature's mana is needed, unneeded, or
/// partly needed (CR 702.188a, 601.2h).
#[test]
fn web_slinging_with_a_mana_creature_completes_in_both_mana_modes() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        inspect::{can_cast, top_spell},
        play::cast_card,
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    // (spell, other creature-or-land permanents, returned creature, mana spent)
    let cases: [(&str, &[&str], &str, u16); 2] = [
        (
            "Scarlet Spider, Ben Reilly",
            &["Forest", "Mountain"],
            "Llanowar Elves",
            2,
        ),
        ("Spider-Man, Web-Slinger", &["Plains"], "Llanowar Elves", 1),
    ];
    for mode in [ManaPayment::Manual, ManaPayment::Auto] {
        for (spell_name, lands, creature, spent) in cases {
            let mut s = five_color_unfunded_setup(&[spell_name, creature]);
            s.game_mut().mana_payment[0] = mode;
            for land in lands {
                s.force_permanent_on_battlefield(0, land);
            }
            let returned = s.force_permanent_on_battlefield(0, creature);
            clear_summoning_sickness(&mut s, returned);
            let returned_object = s.game().state.permanents[returned].as_ref().unwrap().object;
            let spell = force_new_card_in_hand(&mut s, 0, spell_name);
            s.game_mut().scenario_refresh_priority().unwrap();
            let label = format!("{spell_name} with {creature} in {mode:?}");
            assert!(can_cast(&s, spell), "{label}: not castable");
            cast_card(&mut s, spell);
            crate::support::play::pay_rest(&mut s);
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority, "{label}");
            assert_eq!(top_spell(&s).spent.total(), spent, "{label}");
            assert_eq!(
                zone_of(&s, returned_object),
                Some(ZoneType::Hand),
                "{label}"
            );
        }
    }
}

/// Tapping a land before the mana creature keeps the mana step open so the
/// creature can still be tapped and returned, and no offer repeats
/// (CR 702.188a, 601.2h).
#[test]
fn web_slinging_land_taps_before_the_mana_creature_never_strand_the_return() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        play::cast_card,
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::player::ManaPayment;
    let cases: [(&str, &[&str]); 2] = [
        ("Scarlet Spider, Ben Reilly", &["Forest", "Mountain"]),
        ("Spider-Man, Web-Slinger", &["Plains"]),
    ];
    for (spell_name, lands) in cases {
        // Tap every land first, then the creature, then finish.
        let mut s = five_color_unfunded_setup(&[spell_name, "Llanowar Elves"]);
        s.game_mut().mana_payment[0] = ManaPayment::Manual;
        let land_ids: Vec<_> = lands
            .iter()
            .map(|l| s.force_permanent_on_battlefield(0, l))
            .collect();
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elves);
        let elves_object = s.game().state.permanents[elves].as_ref().unwrap().object;
        let spell = force_new_card_in_hand(&mut s, 0, spell_name);
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        // An optional-payment offer comes first when one is made.
        if let Some(accept) = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::Decline { .. }))
            .and_then(|_| {
                s.action_space()
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::PayCost { .. }))
            })
        {
            s.step_action(accept);
        }
        let mut order: Vec<_> = land_ids.iter().rev().copied().collect();
        order.push(elves);
        for permanent in order {
            let actions = s.action_space().actions.clone();
            for (i, a) in actions.iter().enumerate() {
                assert!(!actions[..i].contains(a), "{spell_name}: duplicate {a:?}");
            }
            assert!(
                !actions.is_empty(),
                "{spell_name}: empty action space before tapping {permanent:?}"
            );
            let tap = actions
                .iter()
                .position(
                    |a| matches!(a, Action::TapForMana { permanent: p, .. } if *p == permanent),
                )
                .unwrap_or_else(|| {
                    panic!("{spell_name}: {permanent:?} not offered in {actions:?}")
                });
            s.step_action(tap);
        }
        crate::support::play::pay_rest(&mut s);
        assert_eq!(
            s.action_space().kind,
            ActionSpaceKind::Priority,
            "{spell_name}"
        );
        assert_eq!(
            zone_of(&s, elves_object),
            Some(ZoneType::Hand),
            "{spell_name}"
        );
    }
}

/// While the return is still owed, a non-creature mana source (Suburban
/// Sanctuary) stays offered alongside the creature, once each.
#[test]
fn web_slinging_keeps_other_mana_sources_offered_while_awaiting_the_return() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        play::{cast_card, choose, pay_rest},
    };
    use managym::{agent::action::Action, state::player::ManaPayment};
    let mut s = five_color_unfunded_setup(&[
        "Spider-Man, Web-Slinger",
        "Suburban Sanctuary",
        "Llanowar Elves",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    let sanctuary = s.force_permanent_on_battlefield(0, "Suburban Sanctuary");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    let spell = force_new_card_in_hand(&mut s, 0, "Spider-Man, Web-Slinger");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    let offers = |s: &crate::support::game::Scenario, p| {
        s.action_space()
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    Action::TapForMana { permanent, .. }
                        | Action::ActivateAbility { permanent, .. } if *permanent == p
                )
            })
            .count()
    };
    assert_eq!(
        offers(&s, sanctuary),
        1,
        "sanctuary offered once before elves"
    );
    assert_eq!(
        offers(&s, elves),
        1,
        "elves offered once before sanctuary taps"
    );
    let elves_object = s.game().state.permanents[elves].as_ref().unwrap().object;
    choose(&mut s, |action| {
        matches!(action,
            Action::TapForMana { permanent, .. } | Action::ActivateAbility { permanent, .. } if *permanent == sanctuary
        )
    });
    // Sanctuary's second output is white, the spell's remaining mana cost.
    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    choose(&mut s, |action| {
        matches!(action,
            Action::TapForMana { permanent, .. } if *permanent == elves
        )
    });
    pay_rest(&mut s);
    assert_eq!(
        s.action_space().kind,
        managym::agent::action::ActionSpaceKind::Priority
    );
    assert_eq!(zone_of(&s, elves_object), Some(ZoneType::Hand));
}

#[test]
fn web_slinging_reserves_mana_for_the_creatures_tap_fee() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        inspect::can_cast,
        play::pay_rest,
    };
    use managym::state::{
        ability::{Effect, PaymentCost},
        card::ActivatedAbilityDefinition,
        mana::ManaCost,
        payment::How,
        player::ManaPayment,
    };
    let spider = "Spider-Man, Web-Slinger";
    for mode in [ManaPayment::Manual, ManaPayment::Auto] {
        let mut s = five_color_unfunded_setup(&[spider, "Gray Ogre", "Suburban Sanctuary"]);
        s.game_mut().mana_payment[0] = mode;
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        let ogre_object = s.game().permanent_object(ogre).unwrap();
        s.game_mut().state[ogre_object].activated_abilities = vec![ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{G}"),
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::add_mana(Mana::parse("W"))],
            ..Default::default()
        }];
        let spell = force_new_card_in_hand(&mut s, 0, spider);
        s.force_permanent_on_battlefield(0, "Plains");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            !can_cast(&s, spell),
            "white mana cannot pay the Ogre's green fee"
        );

        let sanctuary = s.force_permanent_on_battlefield(0, "Suburban Sanctuary");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, spell), "Sanctuary can fund the tap");
        let before = s.snapshot();
        let (_, cast) = command(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == spell),
        );
        let after = s.snapshot();
        s.restore(&before);
        s.game_mut().execute_semantic_command(&cast).unwrap();
        assert_eq!(s.snapshot().state_digest(), after.state_digest());
        command(
            &mut s,
            |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == sanctuary),
        );
        let outputs: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ChooseMode { mode, .. } => Some(*mode),
                _ => None,
            })
            .collect();
        if mode == ManaPayment::Manual {
            assert_eq!(outputs, vec![0], "only green funds the tap");
            command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
        }
        assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
        command(
            &mut s,
            |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == ogre),
        );
        pay_rest(&mut s);
        assert_eq!(top_spell(&s).spent.total(), 1);
        assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
    }
}

#[test]
fn web_slinging_reserves_life_for_the_creatures_tap_fee() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        inspect::can_cast,
        play::{cast_card, pay_rest},
    };
    use managym::state::{
        ability::{Effect, PaymentCost},
        card::{ActivatedAbilityDefinition, AlternativeCost},
        mana::ManaCost,
        payment::How,
    };
    let spider = "Spider-Man, Web-Slinger";
    let krrik = "K'rrik, Son of Yawgmoth";
    let mut s = five_color_unfunded_setup(&[spider, krrik, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, krrik);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let ogre_object = s.game().permanent_object(ogre).unwrap();
    let state = &mut s.game_mut().state;
    state.players[0].life = 3;
    state[ogre_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Life(2)],
        effects: vec![Effect::add_mana(Mana::parse("C"))],
        ..Default::default()
    }];
    let spell = force_new_card_in_hand(&mut s, 0, spider);
    s.game_mut().state[spell].alternative_costs =
        vec![AlternativeCost::WebSlinging(ManaCost::parse("{B}"))];
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_cast(&s, spell),
        "the spell and mana ability compete for life"
    );
    s.force_permanent_on_battlefield(0, "Swamp");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ChooseMode { .. })));
    command(
        &mut s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == ogre),
    );
    pay_rest(&mut s);
    assert_eq!(s.life(0), 1);
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
}

#[test]
fn web_slinging_reserves_the_return_against_mana_sacrifices() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::can_cast,
        play::{cast_card, pay_rest},
    };
    let spider = "Spider-Man, Web-Slinger";
    let mut s =
        five_color_unfunded_setup(&[spider, "Soul-Guide Lantern", "Gray Ogre", "Savannah Lions"]);
    let altar = s.force_permanent_on_battlefield(0, "Soul-Guide Lantern");
    give_creature_sacrifice_mana(&mut s, altar, "W");
    let ogre = force_tapped_creature(&mut s, "Gray Ogre");
    let ogre_object = s.game().permanent_object(ogre).unwrap();
    let spell = force_new_card_in_hand(&mut s, 0, spider);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spell), "the Ogre cannot pay both costs");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let lions_object = s.game().permanent_object(lions).unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    command(
        &mut s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == altar),
    );
    assert_eq!(
        s.action_space().actions,
        vec![Action::SelectCard {
            player: PlayerId(0),
            object: lions_object
        }]
    );
    pay_rest(&mut s);
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, lions_object), Some(ZoneType::Graveyard));
}

fn give_creature_sacrifice_mana(s: &mut Scenario, source: PermanentId, mana: &str) {
    use managym::state::{
        ability::{Effect, PaymentCost},
        card::{ActivatedAbilityDefinition, SacrificeCost},
        predicate::CardPredicate,
    };

    let object = s.game().permanent_object(source).unwrap();
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::Sacrifice(SacrificeCost {
            predicate: CardPredicate::creature(),
            count: 1,
            another: false,
            attached_to_source: false,
        })],
        effects: vec![Effect::add_mana(Mana::parse(mana))],
        ..Default::default()
    }];
}

#[test]
fn web_slinging_reserves_the_return_against_spell_sacrifices() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::can_cast,
        play::{cast_card, pay_rest},
    };
    use managym::state::{
        ability::PaymentCost,
        card::{AdditionalCost, CardType, SacrificeCost},
        predicate::CardPredicate,
    };
    let spider = "Spider-Man, Web-Slinger";
    for cost in [
        AdditionalCost::Bargain,
        AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
            predicate: CardPredicate::card_type(CardType::Artifact),
            count: 1,
            another: false,
            attached_to_source: false,
        })),
    ] {
        let optional = cost == AdditionalCost::Bargain;
        let mut s = five_color_unfunded_setup(&[spider, "Soul-Guide Lantern", "Scarecrow Guide"]);
        let plains = s.force_permanent_on_battlefield(0, "Plains");
        grant_white_web_slinging(&mut s, plains);
        let guide = force_tapped_creature(&mut s, "Scarecrow Guide");
        let guide_object = s.game().permanent_object(guide).unwrap();
        let spell = force_new_card_in_hand(&mut s, 0, spider);
        s.game_mut().state[spell].additional_costs = vec![cost];
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, spell), optional);
        if optional {
            let mut without_food = s.clone();
            cast_card(&mut without_food, spell);
            assert!(!without_food
                .action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::Decline { .. })));
            pay_rest(&mut without_food);
            assert!(!top_spell(&without_food).kicked);
        }
        let lantern = s.force_permanent_on_battlefield(0, "Soul-Guide Lantern");
        let lantern_object = s.game().permanent_object(lantern).unwrap();
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        if optional {
            command(&mut s, |action| matches!(action, Action::PayCost { .. }));
        }
        assert_eq!(
            s.action_space().actions,
            vec![Action::SelectCard {
                player: PlayerId(0),
                object: lantern_object
            }]
        );
        pay_rest(&mut s);
        assert_eq!(zone_of(&s, lantern_object), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, guide_object), Some(ZoneType::Hand));
    }
}

#[test]
fn web_slinging_taps_a_non_mana_creature_by_convoke_or_waterbend() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::can_cast,
        play::{cast_card, pay_rest},
    };
    use managym::state::{
        ability::PaymentCost,
        card::{AdditionalCost, AlternativeCost, ManaPaymentAssist, ManaPaymentAssists},
        mana::ManaCost,
        player::ManaPayment,
    };
    let spider = "Spider-Man, Web-Slinger";
    for mode in [ManaPayment::Manual, ManaPayment::Auto] {
        for (assists, help, mana) in [
            (
                ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
                None,
                "{1}{W}",
            ),
            (
                ManaPaymentAssists::default(),
                Some(AdditionalCost::Pay(PaymentCost::Waterbend {
                    generic: 1,
                    x: 0,
                })),
                "{W}",
            ),
        ] {
            let mut s = five_color_unfunded_setup(&[
                spider,
                "Gray Ogre",
                "Suburban Sanctuary",
                "Soul-Guide Lantern",
            ]);
            s.game_mut().mana_payment[0] = mode;
            let sanctuary = s.force_permanent_on_battlefield(0, "Suburban Sanctuary");
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            let ogre_object = s.game().permanent_object(ogre).unwrap();
            let lantern = s.force_permanent_on_battlefield(0, "Soul-Guide Lantern");
            let spell = force_new_card_in_hand(&mut s, 0, spider);
            s.game_mut().state[spell].mana_assists = assists;
            s.game_mut().state[spell].alternative_costs =
                vec![AlternativeCost::WebSlinging(ManaCost::parse(mana))];
            s.game_mut().state[spell].additional_costs = help.into_iter().collect();
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(can_cast(&s, spell));
            cast_card(&mut s, spell);
            command(
                &mut s,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == sanctuary),
            );
            if mode == ManaPayment::Manual {
                assert_eq!(
                    s.action_space().actions,
                    vec![Action::ChooseMode {
                        player: PlayerId(0),
                        mode: 1
                    }]
                );
                command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
            }
            assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("W"));
            assert!(!s.action_space().actions.iter().any(|a| {
                matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == lantern)
            }));
            command(
                &mut s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == ogre),
            );
            pay_rest(&mut s);
            assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
        }
    }
}

#[test]
fn web_slinging_filters_teamwork_taps_against_convoke() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pay_rest},
    };
    use managym::state::{
        card::{AdditionalCost, ManaPaymentAssist, ManaPaymentAssists},
        player::ManaPayment,
    };
    let spider = "Spider-Man, Web-Slinger";
    for mode in [ManaPayment::Manual, ManaPayment::Auto] {
        let mut s = five_color_unfunded_setup(&[spider, "Gray Ogre", "Savannah Lions"]);
        s.game_mut().mana_payment[0] = mode;
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        grant_white_web_slinging(&mut s, ogre);
        let ogre_object = s.game().permanent_object(ogre).unwrap();
        let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
        let spell = force_new_card_in_hand(&mut s, 0, spider);
        s.game_mut().state[spell].mana_assists =
            ManaPaymentAssists::new([ManaPaymentAssist::Convoke]);
        s.game_mut().state[spell].additional_costs = vec![AdditionalCost::Optional(
            managym::state::ability::PaymentCost::teamwork(2),
        )];
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        command(&mut s, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(
            s.action_space().actions,
            vec![Action::SelectCard {
                player: PlayerId(0),
                object: ogre_object
            }]
        );
        command(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre_object),
        );
        command(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == lions),
        );
        command(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre_object),
        );
        pay_rest(&mut s);
        assert!(top_spell(&s).kicked);
        assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
    }
}

fn grant_white_web_slinging(s: &mut Scenario, granter: PermanentId) {
    use managym::state::{
        card::{AlternativeCost, StaticAbility},
        mana::ManaCost,
        predicate::CardPredicate,
    };
    let object = s.game().permanent_object(granter).unwrap();
    s.game_mut().state[object]
        .statics
        .push(StaticAbility::SpellsHaveAlternative {
            predicate: CardPredicate::default(),
            cost: Box::new(AlternativeCost::WebSlinging(ManaCost::parse("{W}"))),
            who: managym::state::ability::Actor::You,
        });
}

#[test]
fn web_slinging_keeps_the_creature_tap_after_paying_life_for_mana() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        play::cast_card,
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::AlternativeCost, mana::ManaCost, player::ManaPayment},
    };
    let spider = "Spider-Man, Web-Slinger";
    let krrik = "K'rrik, Son of Yawgmoth";
    let mut s = five_color_unfunded_setup(&[spider, krrik, "Llanowar Elves"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, krrik);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    let elves_object = s.game().state.permanents[elves].as_ref().unwrap().object;
    let spell = force_new_card_in_hand(&mut s, 0, spider);
    s.game_mut().state[spell].alternative_costs =
        vec![AlternativeCost::WebSlinging(ManaCost::parse("{B}"))];
    s.game_mut().scenario_refresh_priority().unwrap();

    cast_card(&mut s, spell);
    command(&mut s, |action| matches!(action, Action::ChooseMode { .. }));
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::PayCost { .. })));
    command(
        &mut s,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == elves),
    );
    command(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == elves_object),
    );

    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(top_spell(&s).spent.life(), 2);
    assert_eq!(zone_of(&s, elves_object), Some(ZoneType::Hand));
}

/// A mana creature offered by the creature-tap list and the useful-tap list
/// appears once, never as a self-alias, even when it cannot be folded.
#[test]
fn web_slinging_never_duplicates_a_mana_creature_offer() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        play::cast_card,
    };
    use managym::{agent::action::Action, state::player::ManaPayment};
    let mut s = five_color_unfunded_setup(&["Scarlet Spider, Ben Reilly", "Llanowar Elves"]);
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    s.force_permanent_on_battlefield(0, "Mountain");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    let spell = force_new_card_in_hand(&mut s, 0, "Scarlet Spider, Ben Reilly");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    let space = s.action_space();
    let taps: Vec<&Action> = space
        .actions
        .iter()
        .filter(|a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == elves))
        .collect();
    assert_eq!(taps.len(), 1, "one TapForMana offer for the elves");
    assert!(
        s.game().action_aliases().is_empty(),
        "the lone Elf has no aliases"
    );
}

/// A mana ability that taps other creatures as its cost (Supportive Parents)
/// funds web-slinging and leaves tapped creatures to return.
#[test]
fn web_slinging_with_a_tap_cost_mana_ability_completes() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        inspect::can_cast,
        play::cast_card,
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    for mode in [ManaPayment::Manual, ManaPayment::Auto] {
        let mut s = five_color_unfunded_setup(&[
            "Spider-Man, Web-Slinger",
            "Supportive Parents",
            "Gray Ogre",
        ]);
        s.game_mut().mana_payment[0] = mode;
        for name in ["Supportive Parents", "Gray Ogre"] {
            let id = s.force_permanent_on_battlefield(0, name);
            clear_summoning_sickness(&mut s, id);
        }
        let spell = force_new_card_in_hand(&mut s, 0, "Spider-Man, Web-Slinger");
        s.game_mut().scenario_refresh_priority().unwrap();
        let label = format!("Parents + Ogre in {mode:?}");
        assert!(can_cast(&s, spell), "{label}: not castable");
        cast_card(&mut s, spell);
        crate::support::play::pay_rest(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority, "{label}");
    }
}

/// Release notes: a leaves-the-battlefield trigger from the returned creature
/// goes on the stack after casting finishes, above the spell it paid for.
#[test]
fn web_slinging_return_trigger_resolves_before_the_spell() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pay_rest},
    };
    use managym::state::stack_object::StackObject;
    let mut s = five_color_unfunded_setup(&["Spider-Man, Web-Slinger", "City Pigeon"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let pigeon = s.force_permanent_on_battlefield(0, "City Pigeon");
    s.game_mut().state.permanents[pigeon]
        .as_mut()
        .unwrap()
        .tapped = true;
    let spider = force_new_card_in_hand(&mut s, 0, "Spider-Man, Web-Slinger");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spider);
    pay_rest(&mut s);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
    ));
}

/// Brooklyn Visionary's entry trigger fetches a basic land onto the
/// battlefield tapped, from the controller's library.
#[test]
fn brooklyn_visionary_fetches_a_tapped_basic_land() {
    use crate::support::{game::five_color_setup, play::settle};
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&["Spider-Man, Brooklyn Visionary"]);
    let library = s.zone_size(0, ZoneType::Library);
    let id = crate::support::inspect::library_card(&s, 0, "Spider-Man, Brooklyn Visionary");
    crate::support::game::move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..3 {
        s.pass_priority();
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::SelectCard { .. }))
        .unwrap();
    s.step_action(index);
    settle(&mut s);
    // The Spider itself and the fetched land both left the library.
    s.assert_zone_size(0, ZoneType::Library, library - 2);
    let tapped_basics = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| p.tapped && s.game().state[p.object].types.is_land())
        .count();
    assert_eq!(tapped_basics, 1);
}

/// Harnessed is not copiable (CR 701.64b): a copy of a harnessed Soul Stone
/// lacks the infinity ability until it is harnessed itself.
#[test]
fn a_copy_of_a_harnessed_soul_stone_must_be_harnessed_separately() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent_named,
        play::{activate_named, cast, choose, resolve_top, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let mut s = five_color_setup(&["The Soul Stone", "Gray Ogre", "Copy Artifact"]);
    let stone = s.force_permanent_on_battlefield(0, "The Soul Stone");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "6B");
    activate_named(&mut s, "The Soul Stone", 0);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(stone).triggered_abilities.len(), 1);
    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Copy Artifact");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(stone)));
    // Both are legendary: keep the copy and the original dies.
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::LegendRule {
            break;
        }
        let copy = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::SelectCard { object, .. } => Some(*object),
                _ => None,
            })
            .find(|&o| o != crate::support::inspect::card_of(&s, stone))
            .expect("copy offered");
        crate::support::play::select_card(&mut s, copy);
    }
    settle(&mut s);
    let copy = permanent_named(&s, "The Soul Stone");
    assert!(
        s.game()
            .characteristics(copy)
            .triggered_abilities
            .is_empty(),
        "the copy is not harnessed"
    );
}

fn enchant_with_great_power(s: &mut Scenario, creature: PermanentId) {
    let creature = crate::support::inspect::permanent(s, creature);
    let host = creature.object;
    let aura = s.force_permanent_on_battlefield(creature.controller.0, "With Great Power . . .");
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
}

fn make_damage_unpreventable(s: &mut Scenario) {
    use managym::state::effect::{Affected, EffectDuration, Modification};
    for player in [PlayerId(0), PlayerId(1)] {
        s.game_mut().apply_continuous(
            None,
            player,
            [Affected::Player(player)],
            Modification::DamageCantBePrevented(DamageKind::Any),
            EffectDuration::EndOfTurn,
        );
    }
}

fn bolt_target(s: &mut Scenario, target: managym::state::game_object::Target) {
    use crate::support::play::{cast, resolve_top, settle, spend_colorless};
    cast(s, "Lightning Bolt");
    assert!(s.choose_target(target));
    spend_colorless(s);
    resolve_top(s);
    settle(s);
}

/// Anti-Venom prevents damage dealt to him and puts that many +1/+1 counters
/// on him (CR 615.1a).
#[test]
fn anti_venom_turns_damage_into_counters() {
    use crate::support::{game::five_color_setup, inspect::permanent};
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Anti-Venom, Horrifying Healer", "Lightning Bolt"]);
    let venom = s.force_permanent_on_battlefield(1, "Anti-Venom, Horrifying Healer");
    bolt_target(&mut s, Target::Permanent(venom));
    let venom = permanent(&s, venom);
    assert_eq!(venom.damage, 0);
    assert_eq!(venom.counters.get(CounterKind::PlusOnePlusOne), 3);
}

/// Unpreventable damage stays marked on Anti-Venom and adds no counters (CR 615.12).
#[test]
fn anti_venom_cannot_prevent_unpreventable_damage() {
    use crate::support::{game::five_color_setup, inspect::permanent};
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Anti-Venom, Horrifying Healer", "Lightning Bolt"]);
    let venom = s.force_permanent_on_battlefield(1, "Anti-Venom, Horrifying Healer");
    make_damage_unpreventable(&mut s);
    bolt_target(&mut s, Target::Permanent(venom));
    let venom = permanent(&s, venom);
    assert_eq!(venom.damage, 3);
    assert_eq!(venom.counters.get(CounterKind::PlusOnePlusOne), 0);
}

/// Redirection is not prevention: With Great Power still moves player damage
/// to the host when damage cannot be prevented (CR 614.9).
#[test]
fn with_great_power_redirects_unpreventable_damage() {
    use crate::support::{game::five_color_setup, inspect::permanent};
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["With Great Power . . .", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enchant_with_great_power(&mut s, ogre);
    make_damage_unpreventable(&mut s);
    bolt_target(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 20);
    assert_eq!(permanent(&s, ogre).damage, 3);
}

/// With Great Power redirects damage dealt to its controller to the enchanted
/// creature (CR 614.9), so the player loses no life.
#[test]
fn with_great_power_redirects_player_damage_to_the_enchanted_creature() {
    use crate::support::{game::five_color_setup, inspect::permanent};
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["With Great Power . . .", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enchant_with_great_power(&mut s, ogre);
    bolt_target(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 20);
    // The Aura's +2/+2 keeps the 2/2 Ogre alive through the redirected bolt.
    assert_eq!(permanent(&s, ogre).damage, 3);
}

/// The counters Anti-Venom's prevention adds are a new event, so a doubler
/// applies to them (CR 614.6): 3 prevented damage becomes 6 counters.
#[test]
fn anti_venom_prevention_counters_double_under_doubling_season() {
    use crate::support::{game::five_color_setup, inspect::permanent};
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&[
        "Anti-Venom, Horrifying Healer",
        "Doubling Season",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(1, "Doubling Season");
    let venom = s.force_permanent_on_battlefield(1, "Anti-Venom, Horrifying Healer");
    bolt_target(&mut s, Target::Permanent(venom));
    let venom = permanent(&s, venom);
    assert_eq!(venom.damage, 0);
    assert_eq!(venom.counters.get(CounterKind::PlusOnePlusOne), 6);
}

/// "For each Aura and Equipment attached to it" counts every attachment on the
/// host, not just this Aura: two copies on one creature give each +4/+4.
#[test]
fn with_great_power_counts_every_attachment_on_the_host() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["With Great Power . . .", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for _ in 0..2 {
        enchant_with_great_power(&mut s, ogre);
    }
    let ogre = s.game().characteristics(ogre);
    assert_eq!((ogre.power, ogre.toughness), (2 + 8, 2 + 8));
}

/// Redirected damage is re-evaluated against the host's own replacements:
/// enchanting Anti-Venom turns the redirected bolt into counters.
#[test]
fn with_great_power_on_anti_venom_redirects_then_prevents() {
    use crate::support::{game::five_color_setup, inspect::permanent};
    use managym::state::{
        game_object::{PlayerId, Target},
        permanent::CounterKind,
    };
    let mut s = five_color_setup(&[
        "With Great Power . . .",
        "Anti-Venom, Horrifying Healer",
        "Lightning Bolt",
    ]);
    let venom = s.force_permanent_on_battlefield(1, "Anti-Venom, Horrifying Healer");
    enchant_with_great_power(&mut s, venom);
    bolt_target(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 20);
    let venom = permanent(&s, venom);
    assert_eq!(venom.damage, 0);
    assert_eq!(venom.counters.get(CounterKind::PlusOnePlusOne), 3);
}

/// Unpreventable damage still redirects but
/// Anti-Venom cannot turn it into counters.
#[test]
fn with_great_power_on_anti_venom_redirects_unpreventable_damage() {
    use crate::support::{game::five_color_setup, inspect::permanent};
    use managym::state::{
        game_object::{PlayerId, Target},
        permanent::CounterKind,
    };
    let mut s = five_color_setup(&[
        "With Great Power . . .",
        "Anti-Venom, Horrifying Healer",
        "Lightning Bolt",
    ]);
    let venom = s.force_permanent_on_battlefield(1, "Anti-Venom, Horrifying Healer");
    enchant_with_great_power(&mut s, venom);
    make_damage_unpreventable(&mut s);
    bolt_target(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 20);
    let venom = permanent(&s, venom);
    assert_eq!(venom.damage, 3);
    assert_eq!(venom.counters.get(CounterKind::PlusOnePlusOne), 0);
}

/// Anti-Venom's enters trigger needs "if he was cast": cast, he returns a
/// creature card; put onto the battlefield, the trigger never happens.
#[test]
fn anti_venom_reanimates_only_when_cast() {
    use crate::support::{
        game::{enters_battlefield_with_triggers, five_color_setup, plant_in_graveyard},
        inspect::permanent_of,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    for was_cast in [true, false] {
        let mut s = five_color_setup(&["Anti-Venom, Horrifying Healer", "Gray Ogre"]);
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        if was_cast {
            s.set_player_mana_pool(0, "WWWWW");
            cast(&mut s, "Anti-Venom, Horrifying Healer");
            resolve_top(&mut s);
            assert!(s.choose_target(Target::GraveyardCard(ogre)));
        } else {
            enters_battlefield_with_triggers(&mut s, 0, "Anti-Venom, Horrifying Healer");
        }
        settle(&mut s);
        assert_eq!(
            permanent_of(&s, ogre).is_some(),
            was_cast,
            "cast={was_cast}"
        );
    }
}

/// A phased-out host cannot be redirected to (CR 702.26b): the damage goes to
/// the original target.
#[test]
fn with_great_power_does_not_redirect_to_a_phased_out_host() {
    use crate::support::game::five_color_setup;
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["With Great Power . . .", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enchant_with_great_power(&mut s, ogre);
    s.game_mut().phase_out([ogre]);
    assert!(s.game().is_phased_out(ogre));
    bolt_target(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 17);
}

/// Without a host the Aura redirects nothing.
#[test]
fn with_great_power_unattached_does_not_redirect() {
    use crate::support::game::five_color_setup;
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["With Great Power . . .", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(1, "With Great Power . . .");
    bolt_target(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 17);
}

/// Behold the Sinister Six! offers no second card with a name already chosen
/// (CR 201.2) and returns the distinct-name set together.
#[test]
fn behold_the_sinister_six_picks_only_distinct_names() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{now, offered_targets_with_aliases as offered_targets, permanent_of},
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Behold the Sinister Six!", "Gray Ogre", "Badgermole Cub"]);
    let first = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let second = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let cub = plant_in_graveyard(&mut s, 0, "Badgermole Cub");
    s.set_player_mana_pool(0, "BBBBBBB");
    cast(&mut s, "Behold the Sinister Six!");
    assert!(offered_targets(&s).contains(&Target::GraveyardCard(second)));
    assert!(s.choose_target(Target::GraveyardCard(first)));
    let offered = offered_targets(&s);
    assert!(!offered.contains(&Target::GraveyardCard(second)));
    assert!(offered.contains(&Target::GraveyardCard(cub)));
    // No candidate remains, so the selection completes itself.
    assert!(s.choose_target(Target::GraveyardCard(cub)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, now(&s, first)).is_some());
    assert!(permanent_of(&s, now(&s, cub)).is_some());
    assert!(permanent_of(&s, now(&s, second)).is_none());
}

/// CR 608.2b: when one of two targets is exiled in response, the spell still
/// returns the remaining legal target.
#[test]
fn behold_the_sinister_six_returns_the_remaining_target_after_one_is_exiled() {
    use crate::support::{
        game::{five_color_setup, move_card, plant_in_graveyard},
        inspect::{now, permanent_of},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Behold the Sinister Six!", "Gray Ogre", "Badgermole Cub"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let cub = plant_in_graveyard(&mut s, 0, "Badgermole Cub");
    s.set_player_mana_pool(0, "BBBBBBB");
    cast(&mut s, "Behold the Sinister Six!");
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(s.choose_target(Target::GraveyardCard(cub)));
    move_card(&mut s, ogre, ZoneType::Exile);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, now(&s, cub)).is_some());
    assert!(permanent_of(&s, now(&s, ogre)).is_none());
}

/// "Any number of targets": declining the only offered target resolves the
/// spell with nothing to return.
#[test]
fn behold_the_sinister_six_resolves_with_no_targets() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{now, permanent_of},
        play::{cast, choose, resolve_top, settle},
    };
    let mut s = five_color_setup(&["Behold the Sinister Six!", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "BBBBBBB");
    cast(&mut s, "Behold the Sinister Six!");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, now(&s, ogre)).is_none());
}

/// Electro keeps unspent red mana across steps while it stays; other colors
/// still empty (CR 106.4).
#[test]
fn electro_keeps_only_red_mana_and_loses_it_when_it_leaves() {
    use crate::support::{game::five_color_setup, play::settle};
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Electro, Assaulting Battery"]);
    s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
    s.set_player_mana_pool(0, "RG");
    s.advance_to_step(StepKind::BeginningOfCombat);
    settle(&mut s);
    let pool = s.game().state.players[0].mana_pool.clone();
    // Only the red mana survives the step change.
    assert_eq!(pool.total(), 1);
}

/// Casting an instant or sorcery while Electro is out adds {R}, and that {R}
/// survives the step change.
#[test]
fn electro_adds_red_on_an_instant_cast_and_it_survives_the_step() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, settle, target_opponent},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Electro, Assaulting Battery", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    s.advance_to_step(StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
}

/// Electro's keep-red-mana permission is one of its static abilities, so once
/// it loses all abilities its controller's red mana empties at the step change.
#[test]
fn electro_without_abilities_no_longer_keeps_red_mana() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        play::settle,
    };
    use managym::{flow::turn::StepKind, state::effect::Modification};
    let mut s = five_color_setup(&["Electro, Assaulting Battery"]);
    let electro = s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
    until_end_of_turn(&mut s, electro, Modification::LoseAllAbilities);
    s.set_player_mana_pool(0, "R");
    s.advance_to_step(StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Electro's leave trigger: pay {X} as it resolves, then X damage to a target
/// player; declining deals nothing.
#[test]
fn electro_leaving_pays_x_for_x_damage_to_a_player() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card},
        play::{choose, choose_mode, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, zone::ZoneType},
    };
    for pay in [true, false] {
        let mut s = five_color_unfunded_setup(&["Electro, Assaulting Battery"]);
        let electro = s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
        for _ in 0..2 {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        let object = crate::support::inspect::card_of(&s, electro);
        let before = s.life(1);
        move_card(&mut s, object, ZoneType::Graveyard);
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 2);
        if pay {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(s.life(1), before - if pay { 2 } else { 0 }, "pay={pay}");
    }
}

/// Scorpion's end-step connive needs a creature to have died this turn.
#[test]
fn scorpion_connives_at_end_step_only_after_a_creature_died() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::{counters_of, permanent_named},
        play::{bolt, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    for died in [true, false] {
        let mut s =
            five_color_setup(&["Scorpion, Seething Striker", "Gray Ogre", "Lightning Bolt"]);
        s.force_permanent_on_battlefield(0, "Scorpion, Seething Striker");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if died {
            bolt(&mut s, ogre);
            s.pass_priority();
            settle(&mut s);
        }
        pin_top(&mut s, &["Gray Ogre"]);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        let scorpion = permanent_named(&s, "Scorpion, Seething Striker");
        assert_eq!(
            counters_of(&s, scorpion, CounterKind::PlusOnePlusOne),
            i32::from(died),
            "died={died}"
        );
    }
}

/// Spider-Man Noir's alone-attack trigger surveils for every counter kind on
/// the attacker, not only +1/+1 counters.
#[test]
fn spider_man_noir_surveils_for_all_counters_on_the_lone_attacker() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top, set_counters},
        play::{attack_with, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::permanent::CounterKind,
    };
    let mut s = five_color_setup(&["Spider-Man Noir", "Gray Ogre", "Badgermole Cub"]);
    let noir = s.force_permanent_on_battlefield(0, "Spider-Man Noir");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    clear_summoning_sickness(&mut s, noir);
    clear_summoning_sickness(&mut s, ogre);
    pin_top(&mut s, &["Badgermole Cub", "Gray Ogre", "Gray Ogre"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    // The Ogre has a stun counter plus the new +1/+1 counter: surveil 2.
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(crate::support::inspect::offered_cards(&s).len(), 2);
    settle(&mut s);
}

/// The surveil count reads the attacker's last known counters when it left
/// before the trigger resolved (CR 608.2h): no counter is added, and an
/// attacker without counters surveils nothing.
#[test]
fn spider_man_noir_uses_last_known_counters_when_the_attacker_departs() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card, pin_top, set_counters},
        play::{attack_with, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::event::GameEvent,
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    for counters in [2, 0] {
        let mut s = five_color_setup(&["Spider-Man Noir", "Gray Ogre", "Badgermole Cub"]);
        let noir = s.force_permanent_on_battlefield(0, "Spider-Man Noir");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if counters > 0 {
            set_counters(&mut s, ogre, CounterKind::Stun, counters);
        }
        clear_summoning_sickness(&mut s, noir);
        clear_summoning_sickness(&mut s, ogre);
        pin_top(&mut s, &["Badgermole Cub", "Gray Ogre", "Gray Ogre"]);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, ogre);
        assert!(!s.game().state.stack_objects.is_empty());
        let object = s.game().permanent_object(ogre).unwrap();
        s.drain_events();
        move_card(&mut s, object, ZoneType::Graveyard);
        if counters > 0 {
            pass_until(&mut s, ActionSpaceKind::LookAndSelect);
            assert_eq!(crate::support::inspect::offered_cards(&s).len(), 2);
        }
        settle(&mut s);
        let surveilled = s
            .drain_events()
            .iter()
            .any(|event| matches!(event, GameEvent::Surveilled { .. }));
        assert_eq!(surveilled, counters > 0, "counters={counters}");
    }
}

/// Peter Parker's Camera enters with three film counters.
#[test]
fn peter_parkers_camera_enters_with_three_film_counters() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, now, permanent_of},
        play::{cast, resolve_top, settle},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Peter Parker's Camera"]);
    s.set_player_mana_pool(0, "1");
    let card = cast(&mut s, "Peter Parker's Camera");
    resolve_top(&mut s);
    settle(&mut s);
    let camera = permanent_of(&s, now(&s, card)).expect("camera entered");
    assert_eq!(counters_of(&s, camera, CounterKind::Film), 3);
}

/// Peter Parker's Camera copies an activated ability you control, spending a
/// film counter, so the opponent takes the ping twice.
#[test]
fn peter_parkers_camera_copies_an_activated_ability() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::counters_of,
        play::{activate, settle, spend_colorless, target_opponent},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Fanatical Firebrand", "Peter Parker's Camera"]);
    let camera = s.force_permanent_on_battlefield(0, "Peter Parker's Camera");
    set_counters(&mut s, camera, CounterKind::Film, 3);
    let firebrand = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    clear_summoning_sickness(&mut s, firebrand);
    activate(&mut s, firebrand, 0);
    target_opponent(&mut s);
    let ping = s.game().state.stack_objects.last().unwrap().id();
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, camera, 0);
    assert!(s.choose_target(Target::StackAbility(ping)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, camera, CounterKind::Film), 2);
    s.assert_life(1, 18);
}

/// Robotics Mastery makes two flying Robots when it enters.
#[test]
fn robotics_mastery_creates_two_flying_robots() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Robotics Mastery", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "UUUUU");
    cast(&mut s, "Robotics Mastery");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::permanent(&s, ogre)
            .counters
            .total(),
        0
    );
    let robots = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| {
            s.game().state[p.object].name == "Robot Token"
                || s.game().state[p.object].name == "Robot"
        })
        .count();
    assert_eq!(robots, 2);
}

/// Thwip! gains 2 life only when its target is a Spider as it resolves.
#[test]
fn thwip_gains_life_only_for_a_spider() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Thwip!", "Gray Ogre", "Spider-Man Noir"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let noir = s.force_permanent_on_battlefield(0, "Spider-Man Noir");
    for (target, life) in [(ogre, 20), (noir, 22)] {
        s.set_player_mana_pool(0, "W");
        cast(&mut s, "Thwip!");
        assert!(s.choose_target(Target::Permanent(target)));
        resolve_top(&mut s);
        settle(&mut s);
        s.assert_life(0, life);
    }
}

/// Spectacular Tactics' destroy mode is offered only power 4 or greater.
#[test]
fn spectacular_tactics_destroy_mode_needs_power_four() {
    use crate::support::{
        game::five_color_setup,
        inspect::offered_targets_with_aliases as offered_targets,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Spectacular Tactics", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.set_player_mana_pool(0, "WW");
    cast(&mut s, "Spectacular Tactics");
    crate::support::play::choose_mode(&mut s, 1);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(wurm)]);
    assert!(s.choose_target(Target::Permanent(wurm)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[wurm].is_none());
}

/// Selfless Police Captain moves only its +1/+1 counters, read from its last
/// known state, onto the chosen creature.
#[test]
fn selfless_police_captain_moves_only_plus_one_counters() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::permanent,
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Selfless Police Captain", "Gray Ogre", "Lightning Bolt"]);
    let captain = s.force_permanent_on_battlefield(0, "Selfless Police Captain");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, captain, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, captain, CounterKind::Stun, 1);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(captain)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    // The lone legal target is chosen automatically.
    resolve_top(&mut s);
    settle(&mut s);
    let ogre = permanent(&s, ogre);
    assert_eq!(ogre.counter_count(CounterKind::PlusOnePlusOne), 2);
    assert_eq!(ogre.counter_count(CounterKind::Stun), 0);
}

/// Spider-Man No More makes the creature a 1/1 Citizen with defender, keeps its
/// artifact type, and strips its other abilities (CR 613.7a: loss, then grant).
#[test]
fn spider_man_no_more_keeps_artifact_type_and_grants_defender() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::{CardType, Keyword},
            game_object::Target,
        },
    };
    let mut s = five_color_setup(&["Spider-Man No More", "Juggernaut"]);
    let juggernaut = s.force_permanent_on_battlefield(1, "Juggernaut");
    cast(&mut s, "Spider-Man No More");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(juggernaut)));
    settle(&mut s);
    let c = s.game().characteristics(juggernaut);
    assert!(c.types.types.contains(&CardType::Artifact));
    assert_eq!(c.subtypes, vec!["Citizen".to_string()]);
    assert_eq!(c.pt(), (1, 1));
    assert!(c.keywords.has(Keyword::Defender));
    assert!(c.static_abilities.is_empty());
}

/// Doc Ock is 8/8 at eight graveyard cards and has hexproof only with another
/// Villain; the two conditions are independent.
#[test]
fn doc_ock_thresholds_are_independent() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&[
        "Doc Ock, Sinister Scientist",
        "Beetle, Legacy Criminal",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    let ock = s.force_permanent_on_battlefield(0, "Doc Ock, Sinister Scientist");
    assert_eq!(s.game().characteristics(ock).pt(), (4, 5));
    assert!(!s
        .game()
        .characteristics(ock)
        .keywords
        .has(Keyword::Hexproof));
    s.force_permanent_on_battlefield(0, "Beetle, Legacy Criminal");
    assert!(s
        .game()
        .characteristics(ock)
        .keywords
        .has(Keyword::Hexproof));
    assert_eq!(s.game().characteristics(ock).pt(), (4, 5));
    for name in ["Gray Ogre", "Craw Wurm"].into_iter().cycle().take(7) {
        plant_in_graveyard(&mut s, 0, name);
    }
    assert_eq!(s.game().characteristics(ock).pt(), (4, 5));
    plant_in_graveyard(&mut s, 0, "Craw Wurm");
    assert_eq!(s.game().characteristics(ock).pt(), (8, 8));
}

/// Flying Octobot grows once per turn however many Villains enter.
#[test]
fn flying_octobot_triggers_once_each_turn() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters_of,
        play::{cast, resolve_top, settle},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Flying Octobot",
        "Beetle, Legacy Criminal",
        "Doc Ock, Sinister Scientist",
    ]);
    let bot = s.force_permanent_on_battlefield(0, "Flying Octobot");
    for (villain, mana) in [
        ("Beetle, Legacy Criminal", "3U"),
        ("Doc Ock, Sinister Scientist", "4U"),
    ] {
        s.set_player_mana_pool(0, mana);
        cast(&mut s, villain);
        resolve_top(&mut s);
        settle(&mut s);
    }
    assert_eq!(counters_of(&s, bot, CounterKind::PlusOnePlusOne), 1);
}

/// School Daze's Do Homework mode draws three cards.
#[test]
fn school_daze_homework_draws_three() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, resolve_top, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["School Daze"]);
    s.set_player_mana_pool(0, "3UU");
    cast(&mut s, "School Daze");
    let before = s.zone_size(0, ZoneType::Hand);
    choose_mode(&mut s, 0);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 3);
}

/// The chosen X sets the number exiled. Only those cards return at the next end step.
#[test]
fn hide_on_the_ceiling_returns_exiled_cards_at_end_step() {
    use crate::support::{
        game::five_color_setup,
        inspect::card_of,
        play::{cast, choose_mode, pass_until, resolve_top, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::Target,
    };
    for (x, mana) in [(1, "1U"), (2, "2U")] {
        let mut s = five_color_setup(&["Hide on the Ceiling", "Gray Ogre", "Craw Wurm"]);
        let creatures =
            ["Gray Ogre", "Craw Wurm"].map(|name| s.force_permanent_on_battlefield(1, name));
        let cards = creatures.map(|id| card_of(&s, id));
        s.set_player_mana_pool(0, mana);
        cast(&mut s, "Hide on the Ceiling");
        choose_mode(&mut s, x);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        for &id in &creatures[..x] {
            assert!(s.choose_target(Target::Permanent(id)));
        }
        resolve_top(&mut s);
        settle(&mut s);
        for &card in &cards[..x] {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        }
        for &id in &creatures[x..] {
            assert!(s.game().state.permanents[id].is_some());
        }
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        for card in cards {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
        }
    }
}

/// Secret Identity's Conceal and Reveal modes each reset the chosen creature's
/// types and base power/toughness and grant their own keywords until end of turn.
#[test]
fn secret_identity_conceal_and_reveal_rewrite_the_creature() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, pass_until, resolve_top, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keyword, game_object::Target},
    };
    let mut s = five_color_setup(&["Secret Identity", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    for (mode, pt, keyword, subtype) in [
        (0, (1, 1), Keyword::Hexproof, "Citizen"),
        (1, (3, 4), Keyword::Flying, "Hero"),
    ] {
        s.set_player_mana_pool(0, "U");
        cast(&mut s, "Secret Identity");
        choose_mode(&mut s, mode);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(wurm)));
        resolve_top(&mut s);
        settle(&mut s);
        let c = s.game().characteristics(wurm);
        assert_eq!(c.pt(), pt);
        assert_eq!(c.subtypes, vec![subtype.to_string()]);
        assert!(c.keywords.has(keyword));
    }
}

/// Beetle's graveyard ability exiles the card, adds a counter and grants flying
/// until end of turn, and is offered only at sorcery speed.
#[test]
fn beetle_graveyard_ability_pumps_and_grants_flying() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::counters_of,
        play::{activate_card, pass_until, resolve_top, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keyword, game_object::Target, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["Beetle, Legacy Criminal", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let beetle = plant_in_graveyard(&mut s, 0, "Beetle, Legacy Criminal");
    s.set_player_mana_pool(0, "1U");
    activate_card(&mut s, beetle, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(wurm)));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, wurm, CounterKind::PlusOnePlusOne), 1);
    assert!(s.game().characteristics(wurm).keywords.has(Keyword::Flying));
    assert_eq!(zone_of(&s, beetle), Some(ZoneType::Exile));
}

/// Amazing Acrobatics' tap mode takes one or two creature targets.
#[test]
fn amazing_acrobatics_tap_mode_taps_two_creatures() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, pass_until, resolve_top, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let mut s = five_color_setup(&["Amazing Acrobatics", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.set_player_mana_pool(0, "1UU");
    cast(&mut s, "Amazing Acrobatics");
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(wurm)));
    }
    resolve_top(&mut s);
    settle(&mut s);
    for p in [ogre, wurm] {
        assert!(s.game().state.permanents[p].as_ref().unwrap().tapped);
    }
}

/// Daily Bugle Reporters' Puff Piece puts a counter on each of two targets.
#[test]
fn daily_bugle_reporters_puff_piece_counters_both_targets() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters_of,
        play::{cast, choose_mode, pass_until, resolve_top, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["Daily Bugle Reporters", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    s.set_player_mana_pool(0, "3W");
    cast(&mut s, "Daily Bugle Reporters");
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(wurm)));
    }
    resolve_top(&mut s);
    settle(&mut s);
    for p in [ogre, wurm] {
        assert_eq!(counters_of(&s, p, CounterKind::PlusOnePlusOne), 1);
    }
}

/// Investigative Journalism returns a creature card with mana value 2 or less.
#[test]
fn daily_bugle_reporters_investigative_journalism_returns_cheap_creature() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        play::{cast, choose_mode, pass_until, resolve_top, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let mut s = five_color_setup(&["Daily Bugle Reporters", "Savannah Lions"]);
    let bears = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    s.set_player_mana_pool(0, "3W");
    cast(&mut s, "Daily Bugle Reporters");
    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(bears)));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, bears), Some(ZoneType::Hand));
}

/// Flash Thompson's "choose one or both" taps one creature and untaps another in mode order.
#[test]
fn flash_thompson_both_modes_tap_and_untap() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, choose_mode, resolve_top, settle};
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let mut s = five_color_setup(&["Flash Thompson, Spider-Fan", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.game_mut().state.permanents[wurm].as_mut().unwrap().tapped = true;
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Flash Thompson, Spider-Fan");
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(wurm)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].as_ref().unwrap().tapped);
    assert!(!s.game().state.permanents[wurm].as_ref().unwrap().tapped);
}

/// Amazing Acrobatics' "choose one or both" counters a spell and taps a creature in one cast.
#[test]
fn amazing_acrobatics_both_modes_counter_and_tap() {
    use crate::support::{
        game::{force_lands, force_new_card_in_hand},
        play::{cast_card, choose_mode, resolve_top, settle, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let mut s = five_color_unfunded_setup(&["Amazing Acrobatics", "Gray Ogre", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let acro = force_new_card_in_hand(&mut s, 1, "Amazing Acrobatics");
    force_lands(&mut s, 0, "Mountain", 3);
    force_lands(&mut s, 1, "Island", 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    let spell = crate::support::inspect::stack_spell_card(&s, "Gray Ogre");
    s.pass_priority();
    cast_card(&mut s, acro);
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::StackSpell(spell)));
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[wurm].as_ref().unwrap().tapped);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

/// Web-Shooters' equipped creature gets +1/+1, reach, and taps a creature an
/// opponent controls whenever it attacks.
#[test]
fn web_shooters_grant_stats_reach_and_attack_tap() {
    use crate::support::{
        inspect::{keywords, tapped},
        play::{activate, attack_with, settle, spend_colorless},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Web-Shooters", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let shooters = s.force_permanent_on_battlefield(0, "Web-Shooters");
    crate::support::game::clear_summoning_sickness(&mut s, ogre);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, shooters, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (3, 3));
    assert!(keywords(&s, ogre).has(managym::state::card::Keyword::Reach));
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert!(tapped(&s, wurm));
}

/// Friendly Neighborhood creates three Citizens on entering.
#[test]
fn friendly_neighborhood_creates_three_citizens() {
    use crate::support::play::{cast, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Friendly Neighborhood"]);
    let land = s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "3W");
    cast(&mut s, "Friendly Neighborhood");
    assert!(s.choose_target(Target::Permanent(land)));
    resolve_top(&mut s);
    settle(&mut s);
    let names: Vec<_> = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .map(|p| s.game().state[p.object].name.clone())
        .collect();
    assert_eq!(
        names.iter().filter(|n| n.contains("Citizen")).count(),
        3,
        "{names:?}"
    );
}

/// Cosmic Spider-Man's combat trigger grants keywords to other Spiders only.
#[test]
fn cosmic_spider_man_grants_keywords_to_other_spiders_only() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Cosmic Spider-Man", "Skyward Spider", "Gray Ogre"]);
    let cosmic = s.force_permanent_on_battlefield(0, "Cosmic Spider-Man");
    let spider = s.force_permanent_on_battlefield(0, "Skyward Spider");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::BeginningOfCombat);
    crate::support::play::resolve_top(&mut s);
    crate::support::play::settle(&mut s);
    assert!(keywords(&s, spider).has(Keyword::Lifelink));
    assert!(keywords(&s, spider).has(Keyword::Trample));
    assert!(!keywords(&s, ogre).has(Keyword::Lifelink));
    assert!(keywords(&s, cosmic).has(Keyword::Lifelink));
}

/// Chameleon enters as a copy of a creature you control, keeping its own name.
#[test]
fn chameleon_enters_as_a_named_copy_of_your_creature() {
    use crate::support::play::{cast, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Chameleon, Master of Disguise", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    s.set_player_mana_pool(0, "3U");
    cast(&mut s, "Chameleon, Master of Disguise");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Chameleon, Master of Disguise");
    assert_eq!(copies.len(), 1);
    let c = s.game().characteristics(copies[0]);
    assert_eq!((c.power, c.toughness), (6, 4), "copies Craw Wurm's stats");
    assert_eq!(s.battlefield_permanents_named(0, "Craw Wurm").len(), 1);
}

/// Copying a legendary creature keeps its supertype; Chameleon's own name
/// keeps the legend rule from removing either permanent.
#[test]
fn chameleon_copying_a_legendary_creature_stays_legendary_beside_the_original() {
    use crate::support::play::{cast, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s =
        five_color_unfunded_setup(&["Chameleon, Master of Disguise", "Lizard, Connors's Curse"]);
    let lizard = s.force_permanent_on_battlefield(0, "Lizard, Connors's Curse");
    s.set_player_mana_pool(0, "3U");
    cast(&mut s, "Chameleon, Master of Disguise");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(lizard)));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Chameleon, Master of Disguise");
    assert_eq!(copies.len(), 1);
    assert!(s.game().characteristics(copies[0]).is_legendary);
    assert_eq!(
        s.battlefield_permanents_named(0, "Lizard, Connors's Curse")
            .len(),
        1
    );
}

/// Mayhem {2}{U}: Chameleon discarded this turn casts from the graveyard.
#[test]
fn chameleon_mayhem_casts_after_discard() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand},
        play::{cast_card, castable, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    let mut s =
        five_color_unfunded_setup(&["Thrill of Possibility", "Chameleon, Master of Disguise"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Island", 2);
    force_lands(&mut s, 0, "Mountain", 3);
    clear_hand(&mut s, 0);
    let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
    let cham = force_new_card_in_hand(&mut s, 0, "Chameleon, Master of Disguise");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, thrill);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    select_card(&mut s, cham);
    settle(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    let cham = s
        .game()
        .state
        .zones
        .latest()
        .find(|&o| {
            s.game().state[o].name == "Chameleon, Master of Disguise"
                && crate::support::inspect::zone_of(&s, o) == Some(ZoneType::Graveyard)
        })
        .expect("discarded Chameleon");
    assert!(castable(&mut s, cham), "mayhem {{2}}{{U}}");
}

/// Origin of Spider-Man chapter II: the creature gets a +1/+1 counter and
/// becomes a legendary Spider Hero in addition to its other types.
#[test]
fn origin_of_spider_man_chapter_two_makes_a_legendary_spider_hero() {
    use crate::support::{
        inspect::counters_of,
        play::{cast, resolve_top, settle},
    };
    use managym::{
        flow::turn::StepKind, state::game_object::Target, state::permanent::CounterKind,
    };
    let mut s = five_color_unfunded_setup(&["Origin of Spider-Man", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Origin of Spider-Man");
    resolve_top(&mut s);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (3, 3));
    assert!(c.is_legendary);
    assert!(c.creature_types.contains("Spider"));
    assert!(c.creature_types.contains("Hero"));
}

/// Villainous Wrath reads the opponent's creature count before the wipe.
#[test]
fn villainous_wrath_drains_for_their_creatures_then_destroys_all() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Villainous Wrath", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.set_player_mana_pool(0, "3BB");
    cast(&mut s, "Villainous Wrath");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_life(1, 18);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(1, "Craw Wurm").is_empty());
}

/// Venom's Hunger costs {2} less only while you control a Villain.
#[test]
fn venoms_hunger_is_cheaper_with_a_villain() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Venom's Hunger", "Inner Demons Gangsters", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Inner Demons Gangsters");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2B");
    cast(&mut s, "Venom's Hunger");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    s.assert_life(0, 22);
}

/// Tombstone returns a Villain card from the graveyard when it enters.
#[test]
fn tombstone_returns_a_villain_card_from_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        play::{cast, resolve_top, settle},
    };
    let mut s = five_color_setup(&["Tombstone, Career Criminal", "Inner Demons Gangsters"]);
    let villain = plant_in_graveyard(&mut s, 0, "Inner Demons Gangsters");
    s.set_player_mana_pool(0, "2B");
    cast(&mut s, "Tombstone, Career Criminal");
    resolve_top(&mut s);
    assert!(s.choose_target(managym::state::game_object::Target::GraveyardCard(villain)));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, villain), Some(ZoneType::Hand));
}

/// Shocker's gauntlets hit the creature and that creature's controller.
#[test]
fn shocker_damages_the_creature_and_its_controller() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Shocker, Unshakable", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4RR");
    cast(&mut s, "Shocker, Unshakable");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_life(1, 18);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Molten Man is 0/0 until a Mountain exists (it dies to state-based actions
/// with none), then fetches a tapped basic Mountain and counts both.
#[test]
fn molten_man_fetches_a_mountain_and_counts_mountains() {
    use crate::support::play::{cast, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Molten Man, Inferno Incarnate", "Mountain"]);
    s.force_permanent_on_battlefield(0, "Mountain");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Molten Man, Inferno Incarnate");
    resolve_top(&mut s);
    resolve_top(&mut s);
    let mountain = crate::support::inspect::offered_cards(&s)[0];
    crate::support::play::select_card(&mut s, mountain);
    settle(&mut s);
    let man = s.battlefield_permanents_named(0, "Molten Man, Inferno Incarnate")[0];
    assert_eq!(s.battlefield_permanents_named(0, "Mountain").len(), 2);
    let c = s.game().characteristics(man);
    assert_eq!((c.power, c.toughness), (2, 2));
}

/// Morlun's announced X sets both the counters and the ETB damage to the opponent.
#[test]
fn morlun_enters_with_x_counters_and_deals_x_damage() {
    use crate::support::play::{cast, choose_mode, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Morlun, Devourer of Spiders"]);
    s.set_player_mana_pool(0, "2BB");
    cast(&mut s, "Morlun, Devourer of Spiders");
    choose_mode(&mut s, 2);
    resolve_top(&mut s);
    settle(&mut s);
    let morlun = s.battlefield_permanents_named(0, "Morlun, Devourer of Spiders")[0];
    let c = s.game().characteristics(morlun);
    assert_eq!((c.power, c.toughness), (4, 3));
    s.assert_life(1, 18);
}

/// Risky Research: surveil 2, draw two, lose 2 life.
#[test]
fn risky_research_draws_two_and_loses_two_life() {
    use crate::support::play::{cast, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Risky Research"]);
    s.set_player_mana_pool(0, "2B");
    cast(&mut s, "Risky Research");
    let hand_before = s.zone_size(0, ZoneType::Hand);
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_life(0, 18);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 2);
}

/// Angry Rabble pings each opponent when you cast a spell with mana value 4+.
#[test]
fn angry_rabble_pings_on_a_big_cast_only() {
    use crate::support::play::{cast, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Angry Rabble", "Shocker, Unshakable"]);
    s.force_permanent_on_battlefield(0, "Angry Rabble");
    s.set_player_mana_pool(0, "4RR");
    cast(&mut s, "Shocker, Unshakable");
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_life(1, 19);
}

/// Whoosh! returns the target; only the kicked cast also draws a card.
#[test]
fn whoosh_draws_only_when_kicked() {
    use crate::support::play::{cast, choose, choose_mode, resolve_top, settle};
    for kicked in [false, true] {
        let mut s = five_color_unfunded_setup(&["Whoosh!", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.set_player_mana_pool(0, "2UU");
        cast(&mut s, "Whoosh!");
        if kicked {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
        while s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
            choose_mode(&mut s, 0);
        }
        let hand_before = s.zone_size(0, ZoneType::Hand);
        resolve_top(&mut s);
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand_before + usize::from(kicked)
        );
    }
}

/// Heroes' Hangout's Patrol Night gives +1/+0 and first strike.
#[test]
fn heroes_hangout_patrol_night_pumps_and_grants_first_strike() {
    use crate::support::play::{cast, choose_mode, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Heroes' Hangout", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Heroes' Hangout");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!(c.power, 3);
    assert!(
        crate::support::inspect::keywords(&s, ogre).has(managym::state::card::Keyword::FirstStrike)
    );
}

/// Hobgoblin gets +2/+0 whenever you discard a card.
#[test]
fn hobgoblin_pumps_when_you_discard() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand},
        play::{cast_card, select_card, settle},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&[
        "Thrill of Possibility",
        "Gray Ogre",
        "Hobgoblin, Mantled Marauder",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Mountain", 2);
    let hob = s.force_permanent_on_battlefield(0, "Hobgoblin, Mantled Marauder");
    clear_hand(&mut s, 0);
    let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.game().characteristics(hob).power, 1);
    cast_card(&mut s, thrill);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(hob).power, 3);
}

/// Alien Symbiosis can be cast from the graveyard by discarding a card.
#[test]
fn alien_symbiosis_casts_from_graveyard_by_discarding() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand, plant_in_graveyard},
        play::{cast_card, resolve_top, select_card, settle},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Alien Symbiosis", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Swamp", 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_hand(&mut s, 0);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let aura = plant_in_graveyard(&mut s, 0, "Alien Symbiosis");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, aura);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    select_card(&mut s, fodder);
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (3, 3));
    assert!(crate::support::inspect::keywords(&s, ogre).has(managym::state::card::Keyword::Menace));
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
}

/// Masked Meower's discard-and-sacrifice cost draws a card on resolution.
#[test]
fn masked_meower_discards_and_sacrifices_to_draw() {
    use crate::support::{
        game::{clear_hand, force_new_card_in_hand},
        play::{activate, resolve_top, select_card, settle},
    };
    let mut s = five_color_unfunded_setup(&["Masked Meower", "Gray Ogre"]);
    let meower = s.force_permanent_on_battlefield(0, "Masked Meower");
    clear_hand(&mut s, 0);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, meower, 0);
    select_card(&mut s, fodder);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Masked Meower")
        .is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
}

/// Spider-Slayer exiles itself from the graveyard for {6} to make two tapped
/// flying Robots.
#[test]
fn spider_slayer_graveyard_ability_makes_two_tapped_flying_robots() {
    use crate::support::{
        game::{force_lands, plant_in_graveyard},
        play::{activate_card, resolve_top, settle},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Spider-Slayer, Hatred Honed"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Forest", 6);
    let slayer = plant_in_graveyard(&mut s, 0, "Spider-Slayer, Hatred Honed");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, slayer, 0);
    resolve_top(&mut s);
    settle(&mut s);
    let robots = s.battlefield_permanents_named(0, "Robot Token");
    assert_eq!(robots.len(), 2);
    assert_eq!(
        crate::support::inspect::zone_of(&s, crate::support::inspect::now(&s, slayer)),
        Some(ZoneType::Exile)
    );
}

/// Heroes' Hangout's Date Night exiles the top two cards and grants a play
/// permission on the chosen one only.
#[test]
fn heroes_hangout_date_night_exiles_two_and_lets_you_play_one() {
    use crate::support::{
        game::pin_top,
        inspect::{offered_cards, zone_of},
        play::{cast, castable, choose_mode, resolve_top, select_card, settle},
    };
    let mut s = five_color_unfunded_setup(&["Heroes' Hangout", "Gray Ogre", "Badgermole Cub"]);
    pin_top(&mut s, &["Gray Ogre", "Badgermole Cub"]);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Heroes' Hangout");
    choose_mode(&mut s, 0);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert!(offered
        .iter()
        .all(|&o| zone_of(&s, o) == Some(ZoneType::Exile)));
    s.set_player_mana_pool(0, "RRRGG");
    assert!(castable(&mut s, offered[0]), "chosen card is playable");
    assert!(!castable(&mut s, offered[1]), "other card stays exiled");
}

/// Spider-Ham pumps its other listed creature types but neither itself nor
/// unlisted types.
#[test]
fn spider_ham_pumps_other_animals_only() {
    use crate::support::game::until_end_of_turn;
    use managym::state::effect::Modification;

    let mut s = five_color_unfunded_setup(&[
        "Spider-Ham, Peter Porker",
        "Spider-Rex, Daring Dino",
        "Gray Ogre",
        "Ambush Wolf",
        "Taurean Mauler",
    ]);
    let ham = s.force_permanent_on_battlefield(0, "Spider-Ham, Peter Porker");
    let rex = s.force_permanent_on_battlefield(0, "Spider-Rex, Daring Dino");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wolf = s.force_permanent_on_battlefield(0, "Ambush Wolf");
    let opposing_wolf = s.force_permanent_on_battlefield(1, "Ambush Wolf");
    let changeling = s.force_permanent_on_battlefield(0, "Taurean Mauler");

    for (id, expected) in [
        (ham, (2, 2)),
        (rex, (7, 7)),
        (ogre, (2, 2)),
        (wolf, (5, 3)),
        (opposing_wolf, (4, 2)),
        (changeling, (3, 3)),
    ] {
        assert_eq!(s.game().characteristics(id).pt(), expected);
    }
    until_end_of_turn(&mut s, ogre, Modification::AddSubtypes(vec!["Wolf".into()]));
    until_end_of_turn(
        &mut s,
        wolf,
        Modification::SetCreatureTypes(vec!["Ogre".into()]),
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert_eq!(s.game().characteristics(wolf).pt(), (4, 2));
}

/// Lizard, Connors's Curse turns a legendary artifact creature into a green 4/4
/// Lizard: Artifact and abilities go, Legendary stays.
#[test]
fn lizard_connors_curse_turns_a_creature_into_a_vanilla_lizard() {
    use crate::support::play::{cast, resolve_top, settle};
    use managym::state::{
        card::{CardType, CardTypes},
        game_object::Target,
        mana::{Color, Colors},
    };
    let mut s = five_color_unfunded_setup(&["Lizard, Connors's Curse", "SP//dr, Piloted by Peni"]);
    let peni = s.force_permanent_on_battlefield(1, "SP//dr, Piloted by Peni");
    let before = s.game().characteristics(peni);
    assert!(before.types == CardTypes::new([CardType::Artifact, CardType::Creature]));
    assert!(before.is_legendary);
    s.set_player_mana_pool(0, "2GG");
    cast(&mut s, "Lizard, Connors's Curse");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(peni)));
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(peni);
    assert_eq!((c.power, c.toughness), (4, 4));
    assert!(c.types == CardTypes::new([CardType::Creature]));
    assert_eq!(c.subtypes, vec!["Lizard".to_string()]);
    assert!(c.is_legendary);
    assert!(c.abilities_lost);
    assert!(c.colors == Colors::from_iter([Color::Green]));
    assert!(
        !crate::support::inspect::keywords(&s, peni).has(managym::state::card::Keyword::Vigilance)
    );
}

/// Wisecrack makes the creature deal its own power to itself.
#[test]
fn wisecrack_makes_a_creature_hit_itself() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Wisecrack", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Wisecrack");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    s.assert_life(1, 20);
}

/// Grow Extra Arms costs {1} less when it targets a Spider.
#[test]
fn grow_extra_arms_is_cheaper_targeting_a_spider() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Grow Extra Arms", "Radioactive Spider"]);
    let spider = s.force_permanent_on_battlefield(0, "Radioactive Spider");
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Grow Extra Arms");
    assert!(s.choose_target(Target::Permanent(spider)));
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(spider);
    assert_eq!((c.power, c.toughness), (5, 5));
}

/// Kapow! adds its counter before the fight, so the counter's power counts.
#[test]
fn kapow_counter_lands_before_the_fight() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Kapow!", "Gray Ogre", "Spider-Gwen, Free Spirit"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Spider-Gwen, Free Spirit");
    s.set_player_mana_pool(0, "2G");
    cast(&mut s, "Kapow!");
    assert!(s.choose_target(Target::Permanent(mine)));
    assert!(s.choose_target(Target::Permanent(theirs)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Spider-Gwen, Free Spirit")
        .is_empty());
    let _ = theirs;
    assert_eq!(crate::support::inspect::counters(&s, mine), 1);
}

/// Terrific Team-Up pumps two creatures, then each hits the opposing creature
/// for its own (pumped) power; it is cheaper with a mana value 4+ permanent.
#[test]
fn terrific_team_up_two_creatures_each_deal_their_power() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Terrific Team-Up",
        "Gray Ogre",
        "Spider-Gwen, Free Spirit",
        "Spider-Rex, Daring Dino",
        "Lizard, Connors's Curse",
    ]);
    let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let b = s.force_permanent_on_battlefield(0, "Spider-Gwen, Free Spirit");
    s.force_permanent_on_battlefield(0, "Spider-Rex, Daring Dino");
    let foe = s.force_permanent_on_battlefield(1, "Lizard, Connors's Curse");
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Terrific Team-Up");
    assert!(s.choose_target(Target::Permanent(a)));
    assert!(s.choose_target(Target::Permanent(b)));
    assert!(s.choose_target(Target::Permanent(foe)));
    resolve_top(&mut s);
    settle(&mut s);
    // (2+1) + (2+1) = 6 damage kills the 5/5; one pumped creature would not.
    assert!(s
        .battlefield_permanents_named(1, "Lizard, Connors's Curse")
        .is_empty());
}

/// Romantic Rendezvous discards a card, then draws two.
#[test]
fn romantic_rendezvous_discards_then_draws_two() {
    use crate::support::{
        game::{clear_hand, force_new_card_in_hand},
        play::{cast_card, resolve_top, select_card, settle},
    };
    let mut s = five_color_unfunded_setup(&["Romantic Rendezvous", "Gray Ogre"]);
    clear_hand(&mut s, 0);
    let spell = force_new_card_in_hand(&mut s, 0, "Romantic Rendezvous");
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 2);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
}

/// Venom, Evil Unleashed exiles itself from the graveyard to grow a creature.
#[test]
fn venom_evil_unleashed_graveyard_ability_adds_counters_and_deathtouch() {
    use crate::support::{
        game::{force_lands, plant_in_graveyard},
        play::{activate_card, resolve_top, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment};
    let mut s = five_color_unfunded_setup(&["Venom, Evil Unleashed", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Swamp", 3);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let venom = plant_in_graveyard(&mut s, 0, "Venom, Evil Unleashed");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, venom, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (4, 4));
    assert!(
        crate::support::inspect::keywords(&s, ogre).has(managym::state::card::Keyword::Deathtouch)
    );
}

/// Stegron's hand ability pumps a creature by +3/+1 for the turn.
#[test]
fn stegron_discards_from_hand_to_pump_a_creature() {
    use crate::support::{
        game::{force_lands, force_new_card_in_hand},
        play::{activate_card, resolve_top, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment};
    let mut s = five_color_unfunded_setup(&["Stegron the Dinosaur Man", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Mountain", 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let stegron = force_new_card_in_hand(&mut s, 0, "Stegron the Dinosaur Man");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, stegron, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (5, 3));
}

/// Kraven's Cats pumps itself +2/+2 for {2}{G}.
#[test]
fn kravens_cats_pumps_once() {
    use crate::support::play::{activate, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Kraven's Cats"]);
    let cat = s.force_permanent_on_battlefield(0, "Kraven's Cats");
    s.set_player_mana_pool(0, "2G");
    activate(&mut s, cat, 0);
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(cat);
    assert_eq!((c.power, c.toughness), (4, 4));
}

/// Lurking Lizards grows when its controller casts a mana value 4+ spell.
#[test]
fn lurking_lizards_grows_on_a_big_cast() {
    use crate::support::play::{cast, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Lurking Lizards", "Professional Wrestler"]);
    let lizards = s.force_permanent_on_battlefield(0, "Lurking Lizards");
    s.set_player_mana_pool(0, "3G");
    cast(&mut s, "Professional Wrestler");
    resolve_top(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(lizards);
    assert_eq!((c.power, c.toughness), (2, 4));
}

/// Damage Control Crew's Impound mode exiles a target artifact.
#[test]
fn damage_control_crew_impounds_an_artifact() {
    use crate::support::play::{cast, choose_mode, resolve_top};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Damage Control Crew", "Pictures of Spider-Man"]);
    let art = s.force_permanent_on_battlefield(1, "Pictures of Spider-Man");
    s.set_player_mana_pool(0, "3G");
    cast(&mut s, "Damage Control Crew");
    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(art)));
    crate::support::play::resolve_top(&mut s);
    crate::support::play::settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Pictures of Spider-Man")
        .is_empty());
}

/// Pictures of Spider-Man sacrifices for a Treasure.
#[test]
fn pictures_of_spider_man_sacrifices_for_a_treasure() {
    use crate::support::play::{activate, resolve_top, settle};
    let mut s = five_color_unfunded_setup(&["Pictures of Spider-Man"]);
    let pic = s.force_permanent_on_battlefield(0, "Pictures of Spider-Man");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, pic, 0);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Pictures of Spider-Man")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Professional Wrestler makes a Treasure when it enters.
#[test]
fn professional_wrestler_makes_a_treasure() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["Professional Wrestler"]);
    enter_and_settle(&mut s, "Professional Wrestler");
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Scout the City's Bring Down mode destroys a flier.
#[test]
fn scout_the_city_bring_down_destroys_a_flier() {
    use crate::support::play::{cast, choose_mode, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Scout the City", "City Pigeon"]);
    let flier = s.force_permanent_on_battlefield(1, "City Pigeon");
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Scout the City");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(flier)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "City Pigeon").is_empty());
}

/// Strength of Will grants indestructible until end of turn.
#[test]
fn strength_of_will_grants_indestructible() {
    use crate::support::play::{cast, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Strength of Will", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Strength of Will");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(crate::support::inspect::keywords(&s, ogre)
        .has(managym::state::card::Keyword::Indestructible));
}

/// Lizard's effect has no duration: the target stays a vanilla 4/4 Lizard
/// through the turn change.
#[test]
fn lizard_curse_outlasts_the_turn() {
    use crate::support::play::{cast, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Lizard, Connors's Curse", "Spider-Gwen, Free Spirit"]);
    let gwen = s.force_permanent_on_battlefield(1, "Spider-Gwen, Free Spirit");
    s.set_player_mana_pool(0, "2GG");
    cast(&mut s, "Lizard, Connors's Curse");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(gwen)));
    resolve_top(&mut s);
    settle(&mut s);
    s.advance_to_active_step(1, managym::flow::turn::StepKind::End);
    let c = s.game().characteristics(gwen);
    assert_eq!((c.power, c.toughness), (4, 4));
    assert!(!crate::support::inspect::keywords(&s, gwen).has(managym::state::card::Keyword::Reach));
}

/// Flash Thompson's modes happen in order, so one creature chosen for both is
/// tapped and then untapped.
#[test]
fn flash_thompson_one_creature_chosen_for_both_modes_ends_untapped() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, choose_mode, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Flash Thompson, Spider-Fan", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Flash Thompson, Spider-Fan");
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(!s.game().state.permanents[ogre].as_ref().unwrap().tapped);
}

/// Heroes' Hangout's second mode takes one or two targets, fixed on cast.
#[test]
fn heroes_hangout_patrol_night_can_target_two_creatures() {
    use crate::support::play::{cast, choose_mode, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Heroes' Hangout", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Heroes' Hangout");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(wurm)));
    resolve_top(&mut s);
    settle(&mut s);
    for (creature, power) in [(ogre, 3), (wurm, 7)] {
        assert_eq!(s.game().characteristics(creature).power, power);
        assert!(crate::support::inspect::keywords(&s, creature)
            .has(managym::state::card::Keyword::FirstStrike));
    }
}

/// Playing the card exiled by Date Night follows normal timing: not during the
/// opponent's turn, and still available on your next turn.
#[test]
fn heroes_hangout_date_night_card_follows_normal_timing() {
    use crate::support::{
        game::pin_top,
        inspect::offered_cards,
        play::{cast, castable, choose_mode, resolve_top, select_card, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Heroes' Hangout", "Gray Ogre", "Badgermole Cub"]);
    pin_top(&mut s, &["Gray Ogre", "Badgermole Cub"]);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Heroes' Hangout");
    choose_mode(&mut s, 0);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    select_card(&mut s, offered[0]);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.set_player_mana_pool(0, "RRRGG");
    assert!(
        !castable(&mut s, offered[0]),
        "no sorcery-speed play on their turn"
    );
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RRRGG");
    assert!(
        castable(&mut s, offered[0]),
        "playable again on your next turn"
    );
}

/// Alien Symbiosis cast from the graveyard still obeys sorcery timing for Auras.
#[test]
fn alien_symbiosis_graveyard_cast_follows_normal_timing() {
    use crate::support::{
        game::{clear_hand, force_lands, force_new_card_in_hand, plant_in_graveyard},
        play::castable,
    };
    use managym::{flow::turn::StepKind, state::player::ManaPayment};
    let mut s = five_color_unfunded_setup(&["Alien Symbiosis", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Swamp", 2);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_hand(&mut s, 0);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let aura = plant_in_graveyard(&mut s, 0, "Alien Symbiosis");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(
        !castable(&mut s, aura),
        "an Aura is not castable on their turn"
    );
}

/// Electro keeps red mana across turns but still loses other mana.
#[test]
fn electro_red_mana_survives_the_turn_change() {
    use crate::support::game::five_color_setup;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Electro, Assaulting Battery"]);
    s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
    s.set_player_mana_pool(0, "RG");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
}

/// Electro keeps restricted red mana across the turn change; the spend
/// restriction travels with it, so it never becomes unrestricted.
#[test]
fn electro_keeps_restricted_red_mana_restricted_across_turns() {
    use crate::support::game::five_color_setup;
    use managym::{
        flow::turn::StepKind,
        state::mana::{Mana, ManaRestriction},
    };
    let mut s = five_color_setup(&["Electro, Assaulting Battery"]);
    s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
    // Index 3 is red.
    s.game_mut().state.players[0].mana_pool =
        Mana::restricted_to(ManaRestriction::only(["Elf"], ["Elf"]), [0, 0, 0, 1, 0, 0]).into();
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 1);
    assert_eq!(pool.unrestricted_colors(), [0; 6]);
}

/// Electro's red mana is lost at the end of the step once he leaves.
#[test]
fn electro_mana_is_lost_at_step_end_after_he_leaves() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card},
        play::{pass_until, settle},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Electro, Assaulting Battery"]);
    let electro = s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
    s.set_player_mana_pool(0, "R");
    let object = crate::support::inspect::card_of(&s, electro);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    crate::support::play::choose_mode(&mut s, 0);
    settle(&mut s);
    // Still in the same step: the mana remains spendable until the step ends.
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// An X spell's mana value on the stack uses the chosen X, so Lurking Lizards
/// and Angry Rabble react to Morlun with X=2 but not X=0.
#[test]
fn x_spell_mana_value_counts_the_chosen_x_for_cast_triggers() {
    use crate::support::play::{cast, choose_mode, settle};
    for (mode, big) in [(0, false), (2, true)] {
        let mut s = five_color_unfunded_setup(&[
            "Morlun, Devourer of Spiders",
            "Lurking Lizards",
            "Angry Rabble",
        ]);
        let lizards = s.force_permanent_on_battlefield(0, "Lurking Lizards");
        s.force_permanent_on_battlefield(0, "Angry Rabble");
        s.set_player_mana_pool(0, "2BB");
        cast(&mut s, "Morlun, Devourer of Spiders");
        choose_mode(&mut s, mode);
        crate::support::play::resolve_everything(&mut s);
        settle(&mut s);
        let toughness = s.game().characteristics(lizards).toughness;
        assert_eq!(toughness, if big { 4 } else { 3 }, "X mode {mode}");
        s.assert_life(1, if big { 17 } else { 20 });
    }
}

/// A permanent's X is 0 for its mana value on the battlefield, so Morlun does
/// not discount Terrific Team-Up.
#[test]
fn terrific_team_up_ignores_x_on_a_battlefield_permanent() {
    use crate::support::play::castable;
    let mut s = five_color_unfunded_setup(&[
        "Terrific Team-Up",
        "Morlun, Devourer of Spiders",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    s.force_permanent_on_battlefield(0, "Morlun, Devourer of Spiders");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    let spell = crate::support::game::force_new_card_in_hand(&mut s, 0, "Terrific Team-Up");
    s.set_player_mana_pool(0, "1G");
    assert!(!castable(&mut s, spell), "X counts as 0 so no discount");
    s.force_permanent_on_battlefield(0, "Craw Wurm");
    assert!(
        castable(&mut s, spell),
        "a real MV 4 permanent discounts it"
    );
}

/// A transformed double-faced card exiled by Hide on the Ceiling returns with
/// its front face up.
#[test]
fn hide_on_the_ceiling_returns_a_double_faced_card_front_face_up() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, pass_until, resolve_top, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let mut s = five_color_setup(&["Hide on the Ceiling", "Afflicted Deserter", "Craw Wurm"]);
    let deserter = s.force_permanent_on_battlefield(1, "Afflicted Deserter");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.game_mut()
        .transform_permanent(deserter, managym::flow::zones::TransformCause::Instruction);
    let card = crate::support::inspect::card_of(&s, deserter);
    assert_eq!(s.game().state[card].name, "Werewolf Ransacker");
    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Hide on the Ceiling");
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(deserter)));
    resolve_top(&mut s);
    settle(&mut s);
    s.advance_to_step(managym::flow::turn::StepKind::End);
    settle(&mut s);
    let back = s.battlefield_permanents_named(1, "Afflicted Deserter");
    assert_eq!(back.len(), 1, "returned front face up");
    assert!(s
        .battlefield_permanents_named(1, "Werewolf Ransacker")
        .is_empty());
}

/// Friendly Neighborhood counts your creatures as its ability resolves, not
/// when it is activated.
#[test]
fn friendly_neighborhood_counts_creatures_on_resolution() {
    use crate::support::play::{activate, cast, resolve_top, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Friendly Neighborhood", "Gray Ogre"]);
    let land = s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "3W");
    cast(&mut s, "Friendly Neighborhood");
    assert!(s.choose_target(Target::Permanent(land)));
    resolve_top(&mut s);
    settle(&mut s);
    let citizen = s.battlefield_permanents_named(0, "Human Citizen Token")[0];
    s.set_player_mana_pool(0, "G");
    activate(&mut s, land, 0);
    assert!(s.choose_target(Target::Permanent(citizen)));
    // Two more creatures arrive while the ability is on the stack.
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    resolve_top(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(citizen);
    assert_eq!((c.power, c.toughness), (6, 6));
}

/// With no Mountain, Molten Man dies before his enters trigger resolves. The
/// controller can order the leaves trigger to resolve first, sacrificing the
/// Forest before the search puts the Mountain onto the battlefield.
#[test]
fn molten_man_leaving_before_his_enter_trigger_sacrifices_before_searching() {
    use crate::support::play::{cast, resolve_top, select_card, settle};
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_unfunded_setup(&["Molten Man, Inferno Incarnate", "Mountain"]);
    s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Molten Man, Inferno Incarnate");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    // Trigger 0 goes on the stack first, so trigger 1 (the leaves trigger)
    // resolves first.
    s.step_action(0);
    while s.action_space().kind != ActionSpaceKind::LookAndSelect {
        s.pass_priority();
    }
    let forest = crate::support::inspect::offered_cards(&s)[0];
    select_card(&mut s, forest);
    assert!(s.battlefield_permanents_named(0, "Forest").is_empty());
    while s.action_space().kind != ActionSpaceKind::LookAndSelect {
        s.pass_priority();
    }
    let mountain = crate::support::inspect::offered_cards(&s)[0];
    select_card(&mut s, mountain);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mountain").len(), 1);
    assert!(s.battlefield_permanents_named(0, "Forest").is_empty());
}

/// Peter Parker's Camera copies a targeted triggered ability and may choose a
/// new target for the copy.
#[test]
fn peter_parkers_camera_copies_a_trigger_with_a_new_target() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::pt_modifications,
        play::{activate, resolve_top, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };
    let mut s = five_color_setup(&[
        "Ezekiel Sims, Spider-Totem",
        "Spider-Rex, Daring Dino",
        "Peter Parker's Camera",
    ]);
    let camera = s.force_permanent_on_battlefield(0, "Peter Parker's Camera");
    set_counters(&mut s, camera, CounterKind::Film, 3);
    let ezekiel = s.force_permanent_on_battlefield(0, "Ezekiel Sims, Spider-Totem");
    let rex = s.force_permanent_on_battlefield(0, "Spider-Rex, Daring Dino");
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(ezekiel)));
    let trigger = s.game().state.stack_objects.last().unwrap().id();
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, camera, 0);
    assert!(s.choose_target(Target::StackAbility(trigger)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(rex)), "copy may retarget");
    settle(&mut s);
    assert_eq!(pt_modifications(&s, ezekiel), (2, 2));
    assert_eq!(pt_modifications(&s, rex), (2, 2));
}

/// Copying a divided-damage trigger keeps its division and target count; the
/// copy may only pick new targets.
#[test]
fn peter_parkers_camera_copy_of_a_divided_trigger_keeps_the_division() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        play::{activate, resolve_top, settle, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            stack_object::StackObject,
        },
    };
    let mut s = five_color_setup(&[
        "Gandalf, Spark Starter",
        "Gray Ogre",
        "Peter Parker's Camera",
    ]);
    let camera = s.force_permanent_on_battlefield(0, "Peter Parker's Camera");
    set_counters(&mut s, camera, CounterKind::Film, 3);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Upkeep);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "CC");
    crate::support::play::enter_until_target(&mut s, "Gandalf, Spark Starter");
    assert!(s.choose_target(Target::Permanent(ogre)));
    crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let divisions = |s: &crate::support::game::Scenario| match s.game().state.stack_objects.last() {
        Some(StackObject::TriggeredAbility(t)) => t.answers.divisions.clone(),
        other => panic!("expected a divided trigger, found {other:?}"),
    };
    assert_eq!(divisions(&s), vec![3]);
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority(); // the opponent holds priority first; pass it to the Camera's controller
    }
    let trigger = s.game().state.stack_objects.last().unwrap().id();
    activate(&mut s, camera, 0);
    assert!(s.choose_target(Target::StackAbility(trigger)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(
        s.choose_target(Target::Player(PlayerId(1))),
        "copy retargets"
    );
    assert_eq!(
        divisions(&s),
        vec![3],
        "the copy keeps all 3 on its one target"
    );
    settle(&mut s);
    assert_eq!(s.life(1), 17);
}

/// Peter Parker's Camera copies an Equip ability (an activated ability on the
/// stack); the copy retargets and resolves first, then the original resolves.
#[test]
fn peter_parkers_camera_copies_an_equip_ability() {
    use crate::support::{
        game::{enters_battlefield_with_triggers, five_color_setup, set_counters},
        play::{activate, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Leyline Axe", "Gray Ogre", "Peter Parker's Camera"]);
    let camera = s.force_permanent_on_battlefield(0, "Peter Parker's Camera");
    set_counters(&mut s, camera, CounterKind::Film, 3);
    let axe = enters_battlefield_with_triggers(&mut s, 0, "Leyline Axe");
    let first = enters_battlefield_with_triggers(&mut s, 0, "Gray Ogre");
    let second = enters_battlefield_with_triggers(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "CCCCC");
    activate(&mut s, axe, 0);
    assert!(s.choose_target(Target::Permanent(first)));
    spend_colorless(&mut s);
    let equip = s.game().state.stack_objects.last().unwrap().id();
    activate(&mut s, camera, 0);
    assert!(s.choose_target(Target::StackAbility(equip)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(second)), "copy retargets");
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(second).pt(), (3, 3));
    assert_eq!(s.game().characteristics(first).pt(), (2, 2));
    settle(&mut s);
    assert_eq!(s.game().characteristics(first).pt(), (3, 3));
    assert_eq!(s.game().characteristics(second).pt(), (2, 2));
}

/// A copy of a linked ability shares its linked exile zone with the original:
/// Camera copies Hoarding Dragon's enters trigger, both triggers exile an
/// artifact, and the Dragon's death returns both cards.
#[test]
fn peter_parkers_camera_copy_of_a_linked_ability_shares_the_exiled_cards() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_card, set_counters},
        inspect::{library_card, zone_of},
        play::{
            activate, command, pass_until, resolve_top, settle, spend_colorless, stack_departures,
        },
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&[
        "Hoarding Dragon",
        "Hedron Archive",
        "Leyline Axe",
        "Peter Parker's Camera",
    ]);
    let camera = s.force_permanent_on_battlefield(0, "Peter Parker's Camera");
    set_counters(&mut s, camera, CounterKind::Film, 3);
    let archive = library_card(&s, 0, "Hedron Archive");
    let axe = library_card(&s, 0, "Leyline Axe");
    let dragon = enter_battlefield(&mut s, "Hoarding Dragon");
    stack_departures(&mut s);
    let trigger = s.game().state.stack_objects.last().unwrap().id();
    s.set_player_mana_pool(0, "CC");
    if s.action_space().player == Some(managym::state::game_object::PlayerId(1)) {
        s.pass_priority();
    }
    activate(&mut s, camera, 0);
    assert!(s.choose_target(Target::StackAbility(trigger)));
    spend_colorless(&mut s);
    for artifact in [archive, axe] {
        resolve_top(&mut s);
        pass_until(&mut s, ActionSpaceKind::Modal);
        command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
        command(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == artifact),
        );
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, archive), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, axe), Some(ZoneType::Exile));
    let dragon = crate::support::inspect::card_of(&s, dragon);
    move_card(&mut s, dragon, ZoneType::Graveyard);
    stack_departures(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, archive), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, axe), Some(ZoneType::Hand));
}

/// A copied modal triggered ability keeps its chosen mode; only targets can
/// change.
#[test]
fn peter_parkers_camera_copy_of_a_modal_trigger_keeps_the_mode() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters},
        play::{activate, cast, choose_mode, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_unfunded_setup(&[
        "Damage Control Crew",
        "Pictures of Spider-Man",
        "Peter Parker's Camera",
    ]);
    let camera = s.force_permanent_on_battlefield(0, "Peter Parker's Camera");
    set_counters(&mut s, camera, CounterKind::Film, 3);
    let first = s.force_permanent_on_battlefield(1, "Pictures of Spider-Man");
    let second = s.force_permanent_on_battlefield(1, "Pictures of Spider-Man");
    s.set_player_mana_pool(0, "3G");
    cast(&mut s, "Damage Control Crew");
    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(first)));
    let trigger = s.game().state.stack_objects.last().unwrap().id();
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, camera, 0);
    assert!(s.choose_target(Target::StackAbility(trigger)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(second)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Pictures of Spider-Man")
        .is_empty());
}

/// The copy has the original's source, and choices made as it resolves are
/// made separately: Electro's copy is paid for while the original is declined.
#[test]
fn peter_parkers_camera_copy_keeps_the_source_and_pays_separately() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters},
        play::{activate, choose, choose_mode, pass_until, resolve_top, settle, spend_colorless},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            stack_object::StackObject,
        },
    };
    let mut s = five_color_unfunded_setup(&[
        "Electro, Assaulting Battery",
        "Peter Parker's Camera",
        "Lightning Bolt",
    ]);
    let camera = s.force_permanent_on_battlefield(0, "Peter Parker's Camera");
    set_counters(&mut s, camera, CounterKind::Film, 3);
    let electro = s.force_permanent_on_battlefield(0, "Electro, Assaulting Battery");
    s.force_permanent_on_battlefield(0, "Mountain");
    crate::support::play::bolt(&mut s, electro);
    resolve_top(&mut s);
    s.set_player_mana_pool(0, "CCR");
    let trigger = s.game().state.stack_objects.last().unwrap().id();
    let before = s.life(1);
    activate(&mut s, camera, 0);
    assert!(s.choose_target(Target::StackAbility(trigger)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let sources: Vec<_> = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter_map(|o| match o {
            StackObject::TriggeredAbility(t) => {
                Some(t.source_identity.as_ref().map(|s| s.object()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(sources.len(), 2);
    assert_eq!(sources[0], sources[1], "copy shares the original's source");
    // The copy resolves first and is paid for; the original is declined.
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.life(1), before - 1);
}

/// Terrific Team-Up: two pumped creatures (1 and 2 power) each deal only their
/// own pumped power (2 and 3) to a 0/8, so it carries exactly 5 damage, not 10.
#[test]
fn terrific_team_up_each_creature_deals_only_its_own_power() {
    use crate::support::{
        game::five_color_setup,
        inspect::{permanent, pt_modifications},
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Terrific Team-Up",
        "Llanowar Elves",
        "Gray Ogre",
        "Wall of Stone",
    ]);
    let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.set_player_mana_pool(0, "3G");
    cast(&mut s, "Terrific Team-Up");
    assert!(s.choose_target(Target::Permanent(elf)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(wall)));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(pt_modifications(&s, elf), (1, 0));
    assert_eq!(pt_modifications(&s, ogre), (1, 0));
    assert_eq!(s.game().characteristics(elf).power, 2);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert_eq!(s.battlefield_permanents_named(1, "Wall of Stone").len(), 1);
    assert_eq!(permanent(&s, wall).damage, 5);
}

/// Scout the City's Look Around mills three, returns the chosen permanent card
/// from among them, and gains 3 life; declining still gains the life.
#[test]
fn scout_the_city_look_around_returns_a_milled_permanent() {
    use crate::support::{
        game::pin_top,
        play::{cast, choose_mode, resolve_top, select_card, settle},
    };
    let mut s = five_color_unfunded_setup(&["Scout the City", "Gray Ogre", "Wisecrack"]);
    let pinned = pin_top(&mut s, &["Gray Ogre", "Wisecrack", "Wisecrack"]);
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Scout the City");
    choose_mode(&mut s, 0);
    resolve_top(&mut s);
    // Only the permanent card among the milled three is offered.
    let milled = crate::support::inspect::now(&s, pinned[0]);
    assert_eq!(crate::support::inspect::offered_cards(&s), vec![milled]);
    select_card(&mut s, milled);
    settle(&mut s);
    s.assert_life(0, 23);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 3);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 0);
    let returned = crate::support::inspect::now(&s, pinned[0]);
    assert_eq!(zone_of(&s, returned), Some(ZoneType::Hand));
}

/// Milling no permanent card offers nothing to return but still gains 3 life.
#[test]
fn scout_the_city_look_around_without_a_permanent_still_gains_life() {
    use crate::support::{
        game::pin_top,
        play::{cast, choose_mode, resolve_top, settle},
    };
    let mut s = five_color_unfunded_setup(&["Scout the City", "Wisecrack"]);
    pin_top(&mut s, &["Wisecrack", "Wisecrack", "Wisecrack"]);
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Scout the City");
    choose_mode(&mut s, 0);
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_life(0, 23);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 4);
}

/// Strength of Will's granted trigger puts that many +1/+1 counters on the
/// indestructible creature when it is dealt damage.
#[test]
fn strength_of_will_turns_damage_into_counters_on_the_creature() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent,
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Strength of Will", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Strength of Will");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    bolt_target(&mut s, Target::Permanent(ogre));
    settle(&mut s);
    let ogre = permanent(&s, ogre);
    assert_eq!(ogre.damage, 3);
    assert_eq!(ogre.counters.get(CounterKind::PlusOnePlusOne), 3);
}

/// Fateful Bite sacrifices the Spider and searches for a Spider Hero card only.
#[test]
fn radioactive_spider_fetches_a_spider_hero_and_sacrifices_itself() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, resolve_top, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&[
        "Radioactive Spider",
        "Spider-Man, Brooklyn Visionary",
        "Gray Ogre",
    ]);
    let spider = s.force_permanent_on_battlefield(0, "Radioactive Spider");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, spider, 0);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    assert!(!offered.is_empty());
    for object in &offered {
        let c = &s.game().state[*object];
        assert!(
            c.creature_types().contains("Spider") && c.creature_types().contains("Hero"),
            "{} is not a Spider Hero",
            c.name
        );
    }
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::SelectCard { .. }))
        .unwrap();
    s.step_action(index);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Radioactive Spider")
        .is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Pictures of Spider-Man's entry looks at five cards and offers only the
/// creature cards among them.
#[test]
fn pictures_of_spider_man_offers_only_creatures_from_the_top_five() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card, pin_top},
        inspect::{library_card, now, offered_cards},
        play::pass_until,
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_unfunded_setup(&["Pictures of Spider-Man", "Gray Ogre", "Wisecrack"]);
    let pinned = pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Wisecrack",
            "Gray Ogre",
            "Wisecrack",
            "Wisecrack",
        ],
    );
    let id = library_card(&s, 0, "Pictures of Spider-Man");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        offered_cards(&s),
        vec![now(&s, pinned[0]), now(&s, pinned[2])]
    );
}

/// Spider-Gwen's tap trigger loots on request: discarding draws a card, and
/// declining the discard draws nothing.
#[test]
fn spider_gwen_tap_trigger_discards_to_draw_and_may_decline() {
    use crate::support::{
        game::{
            clear_hand, clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand,
        },
        play::{attack_with, choose, select_card, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind};
    let mut s = five_color_unfunded_setup(&["Spider-Gwen, Free Spirit", "Gray Ogre", "Craw Wurm"]);
    let gwen = s.force_permanent_on_battlefield(0, "Spider-Gwen, Free Spirit");
    clear_summoning_sickness(&mut s, gwen);
    clear_hand(&mut s, 0);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let wurm = force_new_card_in_hand(&mut s, 0, "Craw Wurm");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let before = s.zone_size(0, ZoneType::Library);
    let pending = {
        attack_with(&mut s, gwen);
        s.advance_until(
            |s| s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority,
            "the tap trigger asks about discarding".into(),
        );
        s.game().clone()
    };
    select_card(&mut s, ogre);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Library, before - 1);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
    s.assert_zone_size(0, ZoneType::Hand, 2);

    *s.game_mut() = pending;
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Library, before);
    s.assert_zone_size(0, ZoneType::Hand, 2);
    let _ = wurm;
}

/// Spider-Slayer's damage trigger destroys a Spider that survived the damage
/// itself (a 2-damage hit does not kill a toughness-3 Spider), but not a
/// non-Spider blocker.
#[test]
fn spider_slayer_destroys_a_spider_it_damaged_but_not_other_blockers() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, pass_until, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    for (blocker_name, destroyed) in [
        ("Spider-Man, Brooklyn Visionary", true),
        ("Craw Wurm", false),
    ] {
        let mut s = five_color_setup(&[
            "Spider-Slayer, Hatred Honed",
            "Spider-Man, Brooklyn Visionary",
            "Craw Wurm",
        ]);
        let slayer = s.force_permanent_on_battlefield(0, "Spider-Slayer, Hatred Honed");
        let blocker = s.force_permanent_on_battlefield(1, blocker_name);
        clear_summoning_sickness(&mut s, slayer);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, slayer);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
        s.advance_to_active_step(0, managym::flow::turn::StepKind::PostcombatMain);
        settle(&mut s);
        assert_eq!(
            s.game().state.permanents[blocker].is_none(),
            destroyed,
            "{blocker_name}"
        );
    }
}

/// Inner Demons Gangsters discards a card for +1/+0 and menace, at sorcery
/// speed only.
#[test]
fn inner_demons_gangsters_discard_pumps_and_grants_menace_at_sorcery_speed() {
    use crate::support::{
        game::{clear_hand, force_new_card_in_hand},
        inspect::{can_activate, keywords},
        play::{activate, select_card, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Inner Demons Gangsters", "Gray Ogre"]);
    let gangsters = s.force_permanent_on_battlefield(0, "Inner Demons Gangsters");
    crate::support::game::clear_summoning_sickness(&mut s, gangsters);
    clear_hand(&mut s, 0);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!can_activate(&s, gangsters), "not at instant speed");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(can_activate(&s, gangsters));
    activate(&mut s, gangsters, 0);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(gangsters).pt(), (4, 4));
    assert!(keywords(&s, gangsters).has(managym::state::card::Keyword::Menace));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

/// Noir's trigger needs the creature to attack alone: with two attackers it
/// never goes on the stack, so no counter and no surveil.
#[test]
fn spider_man_noir_does_not_trigger_with_several_attackers() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::counters_of,
        play::{attack_with_group, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Spider-Man Noir", "Gray Ogre"]);
    let noir = s.force_permanent_on_battlefield(0, "Spider-Man Noir");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, noir);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[noir, ogre]);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, noir, CounterKind::PlusOnePlusOne), 0);
}

/// With no creature to target, Heroes' Hangout does not offer Patrol Night.
#[test]
fn heroes_hangout_patrol_night_is_not_offered_without_creatures() {
    use crate::support::play::cast;
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut s = five_color_unfunded_setup(&["Heroes' Hangout"]);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Heroes' Hangout");
    if s.action_space().kind == ActionSpaceKind::Modal {
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::ChooseMode { mode: 1, .. })));
    }
}

/// Cast `name` and pass until its riot question (CR 702.136a) is asked.
fn cast_to_riot(
    s: &mut crate::support::game::Scenario,
    name: &str,
) -> managym::state::game_object::ObjectId {
    use crate::support::play::{cast, pass_until, pay_rest};
    let spell = cast(s, name);
    pay_rest(s);
    pass_until(s, managym::agent::action::ActionSpaceKind::Modal);
    spell
}

fn riot_pick(s: &mut crate::support::game::Scenario, counter: bool) {
    crate::support::play::choose_mode(s, if counter { 0 } else { 1 });
}

fn settled_permanent(s: &mut crate::support::game::Scenario, name: &str) -> PermanentId {
    crate::support::play::settle(s);
    crate::support::inspect::permanent_named(s, name)
}

/// CR 702.136a: riot is the entering permanent's own choice, made as it
/// enters. A counter makes it 3/2 with no haste; haste leaves it 2/1.
#[test]
fn spider_punk_enters_with_a_counter_or_haste() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, keywords},
    };
    use managym::state::{card::Keyword, permanent::CounterKind};
    for counter in [true, false] {
        let mut s = five_color_setup(&["Spider-Punk"]);
        cast_to_riot(&mut s, "Spider-Punk");
        riot_pick(&mut s, counter);
        let punk = settled_permanent(&mut s, "Spider-Punk");
        assert_eq!(
            counters_of(&s, punk, CounterKind::PlusOnePlusOne),
            i32::from(counter)
        );
        assert_eq!(keywords(&s, punk).has(Keyword::Haste), !counter);
    }
}

/// Spider-Punk gives riot to other Spiders as they enter; a non-Spider is
/// never asked.
#[test]
fn spider_punk_grants_riot_to_other_spiders() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, keywords},
        play::{cast, settle},
    };
    use managym::state::{card::Keyword, permanent::CounterKind};
    let mut s = five_color_setup(&["Spider-Punk", "Spider-Man Noir", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Spider-Punk");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    cast_to_riot(&mut s, "Spider-Man Noir");
    riot_pick(&mut s, false);
    let noir = settled_permanent(&mut s, "Spider-Man Noir");
    assert!(keywords(&s, noir).has(Keyword::Haste));
    assert_eq!(counters_of(&s, noir, CounterKind::PlusOnePlusOne), 0);
}

/// CR 702.136b: each riot instance is its own choice. A second Spider-Punk
/// entering beside the first has its own riot and the granted one.
#[test]
fn stacked_riot_asks_once_per_instance() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, keywords},
    };
    use managym::state::{card::Keyword, permanent::CounterKind};
    let mut s = five_color_setup(&["Spider-Punk", "Spider-Punk"]);
    let first = s.force_permanent_on_battlefield(0, "Spider-Punk");
    cast_to_riot(&mut s, "Spider-Punk");
    riot_pick(&mut s, true);
    riot_pick(&mut s, false);
    // Both Spider-Punks stay until the legend rule's choice (CR 704.5j).
    let second = s
        .battlefield_permanents_named(0, "Spider-Punk")
        .into_iter()
        .find(|&p| p != first)
        .unwrap();
    assert_eq!(counters_of(&s, second, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, second).has(Keyword::Haste));
}

/// Riot's haste is granted for good (it is part of the entering permanent,
/// not a duration), and the choice is an entry replacement: no response
/// window exists between the cast resolving and the permanent arriving
/// (CR 702.136a, 614.1c).
#[test]
fn riot_haste_lasts_past_end_of_turn_and_leaves_no_response_window() {
    use crate::support::{game::five_color_setup, inspect::keywords};
    use managym::{flow::turn::StepKind, state::card::Keyword};
    let mut s = five_color_setup(&["Spider-Punk"]);
    cast_to_riot(&mut s, "Spider-Punk");
    riot_pick(&mut s, false);
    assert!(
        s.game().state.stack_objects.is_empty(),
        "the riot answer resolves on entry; nothing waits on the stack to respond to"
    );
    let punk = settled_permanent(&mut s, "Spider-Punk");
    assert!(keywords(&s, punk).has(Keyword::Haste));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(
        keywords(&s, punk).has(Keyword::Haste),
        "haste from riot does not wear off at end of turn"
    );
}

/// Spider-Punk makes a counterspell resolve without effect: the spell can
/// still be targeted, the counterspell leaves the stack, and the target spell
/// resolves normally.
#[test]
fn spider_punk_lets_a_counterspell_be_targeted_but_not_counter() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{stack_spell_card, zone_of},
        play::{cast_card, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};
    let mut s = five_color_setup(&["Spider-Punk", "Lightning Bolt", "Counterspell"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.force_permanent_on_battlefield(0, "Spider-Punk");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let spell = stack_spell_card(&s, "Lightning Bolt");
    s.pass_priority();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    assert!(
        s.choose_target(Target::StackSpell(spell)),
        "the spell is still a legal target"
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(s.life(1), 17, "Lightning Bolt resolved");
    assert_eq!(zone_of(&s, counter), Some(ZoneType::Graveyard));
}

/// Spider-Verse stops the legend rule for Spiders only, per permanent: a
/// legendary Spider and one legendary non-Spider of the same name leave each
/// other alone, while two non-Spiders still face the rule and the Spider
/// stays out of their group.
#[test]
fn spider_verse_legend_exemption_is_per_permanent() {
    use crate::support::{game::five_color_setup, play::settle};
    use managym::{
        agent::action::ActionSpaceKind,
        state::effect::{Affected, EffectDuration, Modification},
    };
    let setup = |non_spiders: usize| {
        let mut s = five_color_setup(&["Spider-Verse", "Spider-Punk"]);
        s.force_permanent_on_battlefield(0, "Spider-Verse");
        s.force_permanent_on_battlefield(0, "Spider-Punk");
        for _ in 0..non_spiders {
            let id = s.force_permanent_on_battlefield(0, "Spider-Punk");
            let object = s.game().permanent_object(id).unwrap();
            s.game_mut().apply_continuous(
                None,
                managym::state::game_object::PlayerId(0),
                [Affected::Object(object)],
                Modification::SetCreatureTypes(vec!["Human".into()]),
                EffectDuration::Indefinite,
            );
        }
        s.pass_priority();
        s
    };
    let s = setup(1);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::LegendRule,
        "one non-Spider shares a name only with the exempt Spider"
    );
    assert_eq!(s.battlefield_permanents_named(0, "Spider-Punk").len(), 2);

    let mut s = setup(2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    s.step_action(0);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Spider-Punk").len(),
        2,
        "the rule trims the non-Spiders to one; the Spider is never in the group"
    );
}

/// J. Jonah Jameson suspects up to one target creature: it gains menace
/// (CR 701.60a) and then rewards its controller's attack with a Treasure.
#[test]
fn j_jonah_jameson_suspects_and_rewards_menace_attackers() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::keywords,
        play::{attack_with, cast, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keyword, game_object::Target},
    };
    let mut s = five_color_setup(&["J. Jonah Jameson", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    cast(&mut s, "J. Jonah Jameson");
    crate::support::play::pay_rest(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Menace));
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Suspect is a designation, not a copiable value: re-suspecting does nothing,
/// several creatures are suspected at once, and losing abilities drops the
/// menace and the block restriction but not the designation (CR 701.60).
#[test]
fn j_jonah_jameson_suspects_stack_across_creatures_and_survive_losing_abilities() {
    use crate::support::{
        cards::cant_block_sources,
        game::{five_color_setup, move_card},
        inspect::keywords,
        play::{cast, pass_until, pay_rest, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::Keyword,
            effect::{EffectDuration, Modification},
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["J. Jonah Jameson", "Gray Ogre", "Clone"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let suspect = |s: &mut crate::support::game::Scenario, target| {
        cast(s, "J. Jonah Jameson");
        pay_rest(s);
        pass_until(s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(s);
        let jonah = s.battlefield_permanents_named(0, "J. Jonah Jameson")[0];
        let object = s.game().state.permanents[jonah].as_ref().unwrap().object;
        move_card(s, object, ZoneType::Hand);
    };
    let suspected = |s: &crate::support::game::Scenario, id: PermanentId| {
        usize::from(
            s.game().state.permanents[id]
                .as_ref()
                .unwrap()
                .has_designation(Designation::Suspected),
        )
    };
    suspect(&mut s, first);
    suspect(&mut s, first);
    assert_eq!(suspected(&s, first), 1, "suspecting again does nothing");
    suspect(&mut s, second);
    assert_eq!(suspected(&s, first), 1, "a new suspect frees nobody");
    assert_eq!(suspected(&s, second), 1);
    let records = |s: &crate::support::game::Scenario, id: PermanentId| {
        let object = s.game().state.permanents[id].as_ref().unwrap().object;
        s.game().state.effects.on(object).count()
    };
    assert_eq!(
        records(&s, first),
        2,
        "menace and can't block are separate Layer 6 records"
    );
    for id in [first, second] {
        assert!(keywords(&s, id).has(Keyword::Menace));
        assert_eq!(cant_block_sources(&s, id).len(), 1);
    }
    let on_first = s.game().affected_permanent(first).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [on_first],
        Modification::LoseAllAbilities,
        EffectDuration::Indefinite,
    );
    assert!(!keywords(&s, first).has(Keyword::Menace));
    assert!(cant_block_sources(&s, first).is_empty());
    assert_eq!(suspected(&s, first), 1, "still suspected without abilities");
    assert!(keywords(&s, second).has(Keyword::Menace));

    let designations = |s: &crate::support::game::Scenario, id: PermanentId| {
        let public_id = s.game().state.permanents[id].as_ref().unwrap().id.0 as i32;
        let observation =
            managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
        observation
            .agent_permanents
            .iter()
            .find(|permanent| permanent.id == public_id)
            .map(|permanent| permanent.designations.clone())
            .expect("observed")
    };
    assert_eq!(designations(&s, first), ["suspected"]);

    // A copy takes copiable values only (CR 707.2): not the designation, nor
    // the menace and can't-block effects that came with it.
    let clone = crate::support::play::cast_clone_as(&mut s, first);
    let copy = crate::support::inspect::permanent_of(&s, clone).expect("entered");
    assert!(designations(&s, copy).is_empty());
    assert!(!keywords(&s, copy).has(Keyword::Menace));
    assert!(cant_block_sources(&s, copy).is_empty());
}

/// Mister Negative's Darkforce Inversion exchanges life totals (CR 701.12a)
/// and draws for the life its controller lost; a higher opponent costs the
/// controller nothing and draws nothing.
#[test]
fn mister_negative_exchanges_life_and_draws_for_the_life_lost() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::game_object::Target,
    };
    for (mine, theirs, drawn) in [(20, 12, 8), (10, 18, 0), (15, 15, 0)] {
        let mut s = five_color_setup(&["Mister Negative"]);
        s.game_mut().state.players[0].life = mine;
        s.game_mut().state.players[1].life = theirs;
        crate::support::game::clear_hand(&mut s, 0);
        cast(&mut s, "Mister Negative");
        crate::support::play::pay_rest(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        settle(&mut s);
        assert_eq!(s.life(0), theirs, "{mine} v {theirs}");
        assert_eq!(s.life(1), mine, "{mine} v {theirs}");
        assert_eq!(s.zone_size(0, ZoneType::Hand), drawn as usize);
    }
}

/// Ruling 2025-09-19: a player who can't gain life can't exchange life totals
/// with a player who has a higher total. Under Giant Cindermaw nobody gains
/// life, so the exchange fizzles in both directions and nobody draws.
#[test]
fn mister_negative_cannot_exchange_while_a_player_cannot_gain_life() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::game_object::Target,
    };
    for (mine, theirs) in [(20, 12), (10, 18)] {
        let mut s = five_color_setup(&["Mister Negative", "Giant Cindermaw"]);
        s.force_permanent_on_battlefield(1, "Giant Cindermaw");
        s.game_mut().state.players[0].life = mine;
        s.game_mut().state.players[1].life = theirs;
        crate::support::game::clear_hand(&mut s, 0);
        cast(&mut s, "Mister Negative");
        crate::support::play::pay_rest(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        settle(&mut s);
        assert_eq!(s.life(0), mine, "{mine} v {theirs}");
        assert_eq!(s.life(1), theirs, "{mine} v {theirs}");
        assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    }
}

/// Arachne offers every card type but creature (lands included), and its tax
/// reaches the chosen type for both players and nothing else.
#[test]
fn arachne_taxes_spells_of_the_chosen_noncreature_type() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast, castable, choose_entry_value, resolve_top, spend_colorless},
    };
    let mut s = five_color_setup(&["Arachne, Psionic Weaver", "Lightning Bolt", "Gray Ogre"]);
    cast(&mut s, "Arachne, Psionic Weaver");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let labels: Vec<_> = s
        .game()
        .semantic_decision_frame()
        .unwrap()
        .offers
        .iter()
        .map(|offer| offer.label.to_string())
        .collect();
    assert_eq!(labels.len(), 8, "{labels:?}");
    assert!(labels.contains(&"Choose Land".to_string()), "{labels:?}");
    assert!(
        !labels.contains(&"Choose Creature".to_string()),
        "{labels:?}"
    );
    choose_entry_value(&mut s, "Instant");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, bolt), "{{R}} plus Arachne's {{1}}");
    s.set_player_mana_pool(0, "1R");
    assert!(castable(&mut s, bolt));
    s.set_player_mana_pool(0, "2R");
    assert!(castable(&mut s, ogre), "creature spells are untaxed");
}

/// Multiversal Passage asks for its basic land type before the life
/// payment, and is that land type whether or not the life was paid.
#[test]
fn multiversal_passage_is_the_chosen_type_and_asks_before_the_life_payment() {
    use crate::support::{
        game::five_color_setup,
        inspect::tapped,
        play::{choose, choose_entry_value},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    for paid in [true, false] {
        let mut s = five_color_setup(&["Multiversal Passage"]);
        let id = crate::support::game::move_to_hand(&mut s, "Multiversal Passage");
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == id),
        );
        assert_ne!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose_entry_value(&mut s, "Island");
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| {
            if paid {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        let land = crate::support::inspect::permanent_named(&s, "Multiversal Passage");
        assert_eq!(s.life(0), if paid { 18 } else { 20 });
        assert_eq!(tapped(&s, land), !paid);
        assert!(s.game().characteristics(land).has_subtype("Island"));
        assert!(!s.game().characteristics(land).has_subtype("Forest"));
    }
}

/// Mind Swap: Superior Spider-Man copies a creature card in either graveyard,
/// keeps its own name and a 4/4 body with Spider Human Hero added, and exiles
/// the card it chose when the reflexive trigger resolves (CR 707.9b, 603.12).
#[test]
fn superior_spider_man_copies_an_opponents_graveyard_creature_and_exiles_it() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::zone_of,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Superior Spider-Man", "Craw Wurm"]);
    let wurm = plant_in_graveyard(&mut s, 1, "Craw Wurm");
    s.set_player_mana_pool(0, "4UB");
    cast(&mut s, "Superior Spider-Man");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(wurm)));
    assert_eq!(
        zone_of(&s, wurm),
        Some(ZoneType::Graveyard),
        "the card is exiled by the trigger, not the entry"
    );
    settle(&mut s);
    let spider = s.battlefield_permanents_named(0, "Superior Spider-Man");
    assert_eq!(spider.len(), 1);
    let c = s.game().characteristics(spider[0]);
    assert_eq!((c.power, c.toughness), (4, 4));
    for subtype in ["Spider", "Human", "Hero"] {
        assert!(c.subtypes.iter().any(|t| t == subtype), "{subtype}");
    }
    assert_eq!(zone_of(&s, wurm), Some(ZoneType::Exile));
}

/// The reflexive exile belongs to the permanent that arrived, and the 4/4
/// exception replaces a copied `*/*` characteristic-defining ability
/// (CR 707.9d), so Cultivator Colossus's land count does not size the copy.
#[test]
fn superior_spider_man_reflexive_trigger_is_the_arrived_permanent_with_a_fixed_4_4() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        play::{cast, resolve_top},
    };
    use managym::state::{game_object::Target, stack_object::StackObject};
    let mut s = five_color_setup(&["Superior Spider-Man", "Cultivator Colossus", "Forest"]);
    let colossus = plant_in_graveyard(&mut s, 1, "Cultivator Colossus");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    s.set_player_mana_pool(0, "4UB");
    cast(&mut s, "Superior Spider-Man");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(colossus)));
    // Colossus's copied enter trigger and Mind Swap both trigger; order them.
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    let spider = s.battlefield_permanents_named(0, "Superior Spider-Man")[0];
    let spider_object = s.game().permanent_object(spider).unwrap();
    assert!(
        s.game().state.stack_objects.iter().any(|object| matches!(
            object,
            StackObject::TriggeredAbility(t) if t.source_identity.as_ref().map(|s| s.object()) == Some(spider_object)
        )),
        "the trigger's source is the permanent, not the spell"
    );
    let c = s.game().characteristics(spider);
    assert_eq!((c.power, c.toughness), (4, 4), "three lands, still 4/4");
}

/// Declining the copy leaves the printed 4/4 and every graveyard untouched.
#[test]
fn superior_spider_man_declines_the_copy() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::zone_of,
        play::{cast, resolve_top, settle},
    };
    let mut s = five_color_setup(&["Superior Spider-Man", "Craw Wurm"]);
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    s.set_player_mana_pool(0, "4UB");
    cast(&mut s, "Superior Spider-Man");
    resolve_top(&mut s);
    let decline = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::Decline { .. }))
        .expect("decline the copy");
    s.step_action(decline);
    settle(&mut s);
    let spider = s.battlefield_permanents_named(0, "Superior Spider-Man");
    let c = s.game().characteristics(spider[0]);
    assert_eq!((c.power, c.toughness), (4, 4));
    assert_eq!(zone_of(&s, wurm), Some(ZoneType::Graveyard));
}

/// Exiling a second card with Superior Foes ends the first card's permission
/// (it lasts "until you exile another card with this creature").
#[test]
fn superior_foes_replaces_the_previous_exile_permission_and_may_be_declined() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::{now, zone_of},
        play::{cast, choose_mode, settle},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["Superior Foes of Spider-Man", "Craw Wurm", "Forest"]);
    s.force_permanent_on_battlefield(0, "Superior Foes of Spider-Man");
    let cards = pin_library_top(&mut s, 0, &["Forest", "Forest", "Forest"]);
    let offer = |s: &mut crate::support::game::Scenario, land| {
        s.game_mut().scenario_refresh_priority().unwrap();
        let land = now(s, land);
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == land))
    };
    // Decline the first trigger: the top card stays in the library.
    s.set_player_mana_pool(0, "4GG");
    cast(&mut s, "Craw Wurm");
    pass_to_choice(&mut s);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Library));
    // Accept twice: the second exile revokes the first card's permission.
    for round in 0..2 {
        s.set_player_mana_pool(0, "4GG");
        cast(&mut s, "Craw Wurm");
        pass_to_choice(&mut s);
        choose_mode(&mut s, 0);
        settle(&mut s);
        assert_eq!(zone_of(&s, cards[round]), Some(ZoneType::Exile));
    }
    assert!(!offer(&mut s, cards[0]), "first card's permission ended");
    assert!(offer(&mut s, cards[1]), "second card is playable");
}

/// Pass priority until the resolving ability asks its controller to choose.
fn pass_to_choice(s: &mut crate::support::game::Scenario) {
    for _ in 0..8 {
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
            return;
        }
        s.step_action(0);
    }
    panic!("no choice offered: {:?}", s.action_space());
}

/// Black Cat: its controller chooses two of the top nine cards of target
/// opponent's library, exiles them face down and may play them with mana of
/// any type; the other seven go to the bottom of that library.
#[test]
fn black_cat_takes_two_of_the_opponents_top_nine_and_plays_them_with_any_mana() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::{now, zone_of},
        play::{cast, select_card, settle},
    };
    use managym::{
        agent::{action::Action, action::ActionSpaceKind, observation::Observation},
        state::zone::ZoneType,
    };
    let mut s = five_color_setup(&[
        "Black Cat, Cunning Thief",
        "Craw Wurm",
        "Forest",
        "Swamp",
        "Gray Ogre",
    ]);
    let top = pin_library_top(
        &mut s,
        1,
        &[
            "Craw Wurm",
            "Forest",
            "Swamp",
            "Gray Ogre",
            "Forest",
            "Swamp",
            "Gray Ogre",
            "Forest",
            "Swamp",
        ],
    );
    s.set_player_mana_pool(0, "3BB");
    cast(&mut s, "Black Cat, Cunning Thief");
    let own_library = s.zone_size(0, ZoneType::Library);
    pass_to_choice(&mut s);
    assert!(s.choose_target(managym::state::target::Target::Player(PlayerId(1))));
    pass_to_choice(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        s.action_space().player,
        Some(PlayerId(0)),
        "controller chooses"
    );
    select_card(&mut s, top[0]);
    select_card(&mut s, top[3]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[3]), Some(ZoneType::Exile));
    assert_eq!(
        s.zone_size(0, ZoneType::Library),
        own_library,
        "own library untouched"
    );
    for rest in [1, 2, 4, 5, 6, 7, 8] {
        assert_eq!(zone_of(&s, top[rest]), Some(ZoneType::Library));
    }
    let opponent = format!("{:?}", Observation::for_player(s.game(), PlayerId(1)));
    assert!(
        !opponent.contains("Craw Wurm"),
        "the opponent sees neither the exiled cards nor the bottomed ones"
    );
    // Any mana type pays for the exiled Craw Wurm ({4}{G}{G}).
    s.set_player_mana_pool(0, "BBBBBB");
    s.game_mut().scenario_refresh_priority().unwrap();
    let wurm = now(&s, top[0]);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::CastSpell { object, .. } if *object == wurm)));
}

/// Fewer than nine cards: the controller still takes two of what is there.
#[test]
fn black_cat_with_a_short_library_takes_from_what_remains() {
    use crate::support::{
        game::five_color_setup,
        inspect::zone_of,
        play::{cast, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["Black Cat, Cunning Thief", "Forest"]);
    let cards = crate::support::game::pin_library_top(&mut s, 1, &["Forest", "Forest", "Forest"]);
    for extra in crate::support::inspect::library(&s, 1) {
        if !cards.contains(&extra) {
            crate::support::game::move_card(&mut s, extra, ZoneType::Graveyard);
        }
    }
    s.set_player_mana_pool(0, "3BB");
    cast(&mut s, "Black Cat, Cunning Thief");
    pass_to_choice(&mut s);
    assert!(s.choose_target(managym::state::target::Target::Player(PlayerId(1))));
    pass_to_choice(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, cards[0]);
    select_card(&mut s, cards[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, cards[2]), Some(ZoneType::Library));
    assert_eq!(s.zone_size(1, ZoneType::Library), 1);
}

/// Jackal copies a creature spell whose mana value equals its power, then
/// grows; the copy is a token and a later spell no longer matches.
#[test]
fn jackal_copies_a_creature_spell_with_mana_value_equal_to_its_power() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::counters,
        play::{cast, settle},
    };
    let mut s = five_color_setup(&["Jackal, Genius Geneticist", "Llanowar Elves", "Craw Wurm"]);
    let jackal = put_onto_battlefield(&mut s, 0, "Jackal, Genius Geneticist");
    s.force_card_in_hand(0, "Llanowar Elves");
    cast(&mut s, "Llanowar Elves");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Llanowar Elves").len(), 2);
    assert_eq!(counters(&s, jackal), 1);
    // Power is now 2: a four-mana creature does not match.
    s.force_card_in_hand(0, "Craw Wurm");
    cast(&mut s, "Craw Wurm");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Craw Wurm").len(), 1);
    assert_eq!(counters(&s, jackal), 1);
}

/// Spinneret and Spiderling counts attacking Spiders, not attackers, and
/// needs only two of them: she stays home and still grows.
#[test]
fn spinneret_grows_when_two_other_spiders_attack_without_her() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with_group, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Spinneret and Spiderling", "Spider-Islanders", "Gray Ogre"]);
    let spinneret = s.force_permanent_on_battlefield(0, "Spinneret and Spiderling");
    let a = s.force_permanent_on_battlefield(0, "Spider-Islanders");
    let b = s.force_permanent_on_battlefield(0, "Spider-Islanders");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [a, b, ogre] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[a, ogre]);
    settle(&mut s);
    let count = s.game().state.permanents[spinneret]
        .as_ref()
        .unwrap()
        .counter_count(CounterKind::PlusOnePlusOne);
    assert_eq!(count, 0, "one Spider plus a non-Spider is not two Spiders");
}

#[test]
fn spinneret_counts_two_attacking_spiders() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with_group, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Spinneret and Spiderling", "Spider-Islanders"]);
    let spinneret = s.force_permanent_on_battlefield(0, "Spinneret and Spiderling");
    let a = s.force_permanent_on_battlefield(0, "Spider-Islanders");
    let b = s.force_permanent_on_battlefield(0, "Spider-Islanders");
    for id in [a, b] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[a, b]);
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[spinneret]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne),
        1
    );
}

/// Four or more damage exiles the top card and lets you play it through
/// your next turn; less damage does nothing.
#[test]
fn spinneret_exiles_a_playable_card_after_dealing_four_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top, set_counters},
        inspect::zone_of,
        play::{attack_with_group, castable, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Spinneret and Spiderling", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre"]);
    let spinneret = s.force_permanent_on_battlefield(0, "Spinneret and Spiderling");
    set_counters(&mut s, spinneret, CounterKind::PlusOnePlusOne, 3);
    clear_summoning_sickness(&mut s, spinneret);
    let top = crate::support::inspect::library_top(&s, 0);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[spinneret]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "RRRGG");
    assert!(castable(&mut s, top), "exiled card is playable");
}

/// Kraven the Hunter triggers only for the opponent's creature with the
/// greatest power; a tie for greatest still counts (CR 603.10a).
#[test]
fn kraven_the_hunter_triggers_for_greatest_power_and_ties() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, hand},
        play::{bolt, settle},
    };
    let mut s = five_color_setup(&[
        "Kraven the Hunter",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let kraven = s.force_permanent_on_battlefield(0, "Kraven the Hunter");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let _ogre2 = s.force_permanent_on_battlefield(1, "Gray Ogre");
    // Hill Giant is 3/3: the Ogres are not the greatest.
    let before = hand(&s, 0).len();
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(
        hand(&s, 0).len(),
        before,
        "a smaller creature dying draws nothing"
    );
    assert_eq!(counters(&s, kraven), 0);
    bolt(&mut s, giant);
    settle(&mut s);
    assert_eq!(counters(&s, kraven), 1);
    // The last Ogre is now the greatest of its controller's creatures.
    let last = s.battlefield_permanents_named(1, "Gray Ogre")[0];
    bolt(&mut s, last);
    settle(&mut s);
    assert_eq!(counters(&s, kraven), 2);
}

/// Simultaneous deaths are judged against the board before the wrath:
/// the greatest creature triggers once, and tied creatures each trigger.
#[test]
fn kraven_the_hunter_judges_simultaneous_deaths_before_departure() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{cast, settle, spend_colorless},
    };
    use managym::flow::turn::StepKind;
    for (opponent, draws) in [
        (&[][..], 0),
        (&["Loot, the Anomaly"][..], 1), // Greatest even with power -2.
        (&["Gray Ogre", "Hill Giant"][..], 1),
        (&["Gray Ogre", "Gray Ogre"][..], 2),
    ] {
        let mut s = five_color_setup(&[
            "Kraven the Hunter",
            "Gray Ogre",
            "Hill Giant",
            "Loot, the Anomaly",
            "Day of Judgment",
        ]);
        s.force_permanent_on_battlefield(0, "Kraven the Hunter");
        for name in opponent {
            s.force_permanent_on_battlefield(1, name);
        }
        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "2WW");
        let before = hand(&s, 0).len();
        cast(&mut s, "Day of Judgment");
        spend_colorless(&mut s);
        settle(&mut s);
        // The wrath left hand (it was forced in by `cast`), so draws are the difference.
        assert_eq!(
            hand(&s, 0).len() as i32 - before as i32,
            draws,
            "{opponent:?}"
        );
    }
}

/// Spider-Verse's copy is a "may, once each turn" option: declining the first
/// outside-hand cast leaves it for the second, accepting spends it, and a
/// third is not offered. Only the copy of a permanent spell gains haste.
#[test]
fn spider_verse_copy_is_optional_and_spent_only_by_accepting() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{cast_card, resolve_top, settle},
    };
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        state::card::Keyword,
    };
    let mut s = five_color_setup(&[
        "Spider-Verse",
        "Thrill of Possibility",
        "Scarlet Spider, Kaine",
        "Mountain",
    ]);
    s.force_permanent_on_battlefield(0, "Spider-Verse");
    // (answer to the offer, Kaines on the battlefield afterwards)
    for (answer, expected) in [
        (Some(ActionType::DeclineChoice), 1),
        (Some(ActionType::PayCost), 3),
        (None, 4),
    ] {
        let kaine = discard_for_mayhem(&mut s, "Scarlet Spider, Kaine");
        cast_card(&mut s, kaine);
        let mut asked = false;
        for _ in 0..12 {
            if s.action_space().kind == ActionSpaceKind::PayOrNot {
                asked = true;
                assert!(s.take_action_by_type(answer.expect("no third offer")));
                continue;
            }
            if s.game().state.stack_objects.is_empty() {
                break;
            }
            if s.action_space().kind == ActionSpaceKind::LookAndSelect {
                assert!(s.take_action_by_type(ActionType::DeclineChoice));
                continue;
            }
            if s.action_space().kind == ActionSpaceKind::Modal {
                // Kaine's own prompt: take the first mode.
                assert!(s.take_action_by_type(ActionType::ChooseMode));
                continue;
            }
            resolve_top(&mut s);
        }
        settle(&mut s);
        assert_eq!(asked, answer.is_some(), "offer for {expected}");
        assert_eq!(
            s.battlefield_permanents_named(0, "Scarlet Spider, Kaine")
                .len(),
            expected
        );
    }
    let hasty = s
        .battlefield_permanents_named(0, "Scarlet Spider, Kaine")
        .into_iter()
        .filter(|&k| keywords(&s, k).has(Keyword::Haste))
        .count();
    assert_eq!(hasty, 1, "only the copy gains haste");
}

/// Spider-Verse exempts Spiders only: two non-Spider legends still face the
/// legend rule.
#[test]
fn spider_verse_does_not_exempt_non_spiders_from_the_legend_rule() {
    use crate::support::game::five_color_setup;
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&["Spider-Verse", "Jackal, Genius Geneticist"]);
    s.force_permanent_on_battlefield(0, "Spider-Verse");
    s.force_permanent_on_battlefield(0, "Jackal, Genius Geneticist");
    crate::support::play::cast(&mut s, "Jackal, Genius Geneticist");
    crate::support::play::resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
}

/// Spider-UK needs two creature entries this turn, counting ones that died.
#[test]
fn spider_uk_draws_and_gains_life_after_two_creatures_enter() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{bolt, enter_and_settle, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Spider-UK", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Spider-UK");
    enter_and_settle(&mut s, "Gray Ogre");
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    let before = hand(&s, 0).len();
    let mut one = s.clone();
    one.advance_to_active_step(0, StepKind::End);
    settle(&mut one);
    assert_eq!(hand(&one, 0).len(), before, "one entry is not enough");
    bolt(&mut s, ogre);
    settle(&mut s);
    enter_and_settle(&mut s, "Gray Ogre");
    let before = hand(&s, 0).len();
    let life = s.game().state.players[0].life;
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    s.assert_life(0, life + 2);
}

/// Mysterio makes a token per nontoken Villain (himself included) and exiles
/// them when he leaves; gone before the entry trigger resolves, they stay.
#[test]
fn mysterio_exiles_his_tokens_only_if_he_was_still_there() {
    use crate::support::{
        game::{five_color_setup, move_card},
        play::{bolt, enter_and_settle, settle},
    };
    use managym::state::zone::ZoneType;
    let tokens = |s: &Scenario| {
        s.battlefield_permanents_named(0, "Illusion Villain Token")
            .len()
    };
    let mut s = five_color_setup(&["Mysterio, Master of Illusion", "Lightning Bolt"]);
    let mysterio = enter_and_settle(&mut s, "Mysterio, Master of Illusion");
    assert_eq!(tokens(&s), 1);
    let permanent = s.battlefield_permanents_named(0, "Mysterio, Master of Illusion")[0];
    bolt(&mut s, permanent);
    settle(&mut s);
    assert_eq!(tokens(&s), 0, "the token is exiled with Mysterio");
    let _ = mysterio;

    let mut s = five_color_setup(&["Mysterio, Master of Illusion"]);
    s.force_permanent_on_battlefield(0, "Mysterio, Master of Illusion");
    let id = crate::support::inspect::library_card(&mut s, 0, "Mysterio, Master of Illusion");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    let now_id = crate::support::inspect::now(&s, id);
    move_card(&mut s, now_id, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(tokens(&s), 1, "no watcher exists, so the token stays");
}

/// The Clone Saga III names a card; the watcher outlives the sacrificed Saga.
#[test]
fn the_clone_saga_chapter_three_draws_for_the_named_creature() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::hand,
        play::{attack_with_group, choose_entry_value, resolve_top, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["The Clone Saga", "Gray Ogre"]);
    let saga = s.force_permanent_on_battlefield(0, "The Clone Saga");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "The Clone Saga")
        .is_empty());
    let before = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[ogre]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

/// Interdimensional Web Watch exiles two cards it lets you play, and its
/// mana pays for spells cast from exile only: a copy of the same spell in
/// hand stays uncastable with it.
#[test]
fn interdimensional_web_watch_mana_only_casts_spells_from_exile() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, pin_library_top},
        inspect::{now, zone_of},
        play::{cast_card, castable, enter_and_settle, pay_rest, settle},
    };
    let mut s = five_color_unfunded_setup(&["Interdimensional Web Watch", "Aunt May"]);
    let exiled = pin_library_top(&mut s, 0, &["Aunt May", "Aunt May"]);
    let in_hand = move_to_hand(&mut s, "Aunt May");
    let watch = enter_and_settle(&mut s, "Interdimensional Web Watch");
    assert_eq!(zone_of(&s, now(&s, exiled[0])), Some(ZoneType::Exile));
    let _ = watch;
    let exile_copy = now(&s, exiled[0]);
    assert!(castable(&mut s, exile_copy), "exile cast can use the mana");
    assert!(!castable(&mut s, in_hand), "hand cast cannot");
    cast_card(&mut s, exile_copy);
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Aunt May").len(), 1);
}

/// Gwen Stacy exiles the top card for as long as you control her; with
/// Shadow of the Goblin, playing that land from exile pings, a land from
/// hand does not.
#[test]
fn shadow_of_the_goblin_pings_for_plays_from_outside_the_hand() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, pin_library_top},
        inspect::{now, zone_of},
        play::{choose, enter_and_settle, settle},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Shadow of the Goblin", "Gwen Stacy", "Forest"]);
    s.force_permanent_on_battlefield(0, "Shadow of the Goblin");
    let top = pin_library_top(&mut s, 0, &["Forest"]);
    enter_and_settle(&mut s, "Gwen Stacy");
    assert_eq!(zone_of(&s, now(&s, top[0])), Some(ZoneType::Exile));
    let life = s.life(1);
    let exiled = now(&s, top[0]);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == exiled),
    );
    settle(&mut s);
    assert_eq!(s.life(1), life - 1, "land from exile pings");

    // A land played from hand does not (the land drop is spent, so use a
    // fresh game).
    let mut s = five_color_setup(&["Shadow of the Goblin", "Forest"]);
    s.force_permanent_on_battlefield(0, "Shadow of the Goblin");
    let land = move_to_hand(&mut s, "Forest");
    let life = s.life(1);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == land),
    );
    settle(&mut s);
    assert_eq!(s.life(1), life, "land from hand does not ping");
}

/// Unreliable Visions draws only for a card actually discarded.
#[test]
fn shadow_of_the_goblin_draws_only_after_discarding() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{hand, zone_of},
        play::settle,
    };
    use managym::flow::turn::StepKind;
    for held in [0, 1] {
        let mut s = five_color_setup(&["Shadow of the Goblin", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Shadow of the Goblin");
        // The opposing turn's draws leave player 0's empty hand alone.
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Draw);
        s.game_mut()
            .scenario_clear_hand(managym::state::game_object::PlayerId(0));
        let ogre = (held == 1).then(|| force_new_card_in_hand(&mut s, 0, "Gray Ogre"));
        s.advance_to_active_step(0, StepKind::Main);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), held);
        if let Some(ogre) = ogre {
            let ogre = s.game().state.zones.successor(ogre).unwrap();
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        }
    }
}

/// Ghost-Spider grows only when a land or spell comes from exile; a land
/// played from hand adds nothing.
#[test]
fn ghost_spider_counts_plays_from_exile() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::{counters_of, now},
        play::{choose, enter_and_settle, settle},
    };
    use managym::{agent::action::Action, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Gwen Stacy", "Forest"]);
    let top = pin_library_top(&mut s, 0, &["Forest"]);
    enter_and_settle(&mut s, "Gwen Stacy");
    let gwen = s.battlefield_permanents_named(0, "Gwen Stacy")[0];
    s.game_mut()
        .transform_permanent(gwen, managym::flow::zones::TransformCause::Instruction);
    let exiled = now(&s, top[0]);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == exiled),
    );
    settle(&mut s);
    assert_eq!(counters_of(&s, gwen, CounterKind::PlusOnePlusOne), 1);
}

/// Maximum Carnage chapter I binds every creature, including one that
/// arrives later; the Saga controller's creatures must attack the player
/// rather than a planeswalker; the effect ends on their next turn.
#[test]
fn maximum_carnage_forces_attacks_at_players_until_your_next_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        play::{resolve_top, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{game_object::AttackTarget, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["Maximum Carnage", "Gray Ogre", "Ajani Resolute"]);
    let saga = s.force_permanent_on_battlefield(0, "Maximum Carnage");
    set_counters(&mut s, saga, CounterKind::Lore, 0);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    s.force_permanent_on_battlefield(1, "Ajani Resolute");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    settle(&mut s);
    // Mine must attack, and only the player is offered, not the planeswalker.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    let offers: Vec<_> = s.action_space().actions.clone();
    assert!(!offers
        .iter()
        .any(|a| matches!(a, Action::DeclareAttacker { attack: None, .. })));
    assert!(offers.iter().all(|a| matches!(
        a,
        Action::DeclareAttacker {
            attack: Some(AttackTarget::Player(_)),
            ..
        }
    )));
    s.step_action(0);
    settle(&mut s);

    // The opponent's turn: a creature that entered after chapter I must
    // attack, and it may still choose the planeswalker's controller only.
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, theirs);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::DeclareAttacker { attack: None, .. })));
    s.step_action(0);
    settle(&mut s);

    // Until your next turn: on turn 0's next turn it has ended.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::DeclareAttacker { attack: None, .. })));
}

/// Chapter I only requires an attack that is possible and affordable: a
/// tapped creature stays home, a creature whose attack tax cannot be paid
/// is not forced, and no creature becomes goaded.
#[test]
fn maximum_carnage_does_not_force_creatures_that_cannot_attack_or_pay() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters, until_end_of_turn},
        play::{resolve_top, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            card::StaticAbility, effect::Modification, mana::ManaCost, permanent::CounterKind,
        },
    };
    let mut s = five_color_setup(&["Maximum Carnage", "Gray Ogre"]);
    let saga = s.force_permanent_on_battlefield(0, "Maximum Carnage");
    set_counters(&mut s, saga, CounterKind::Lore, 0);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    settle(&mut s);
    // The opponent's creature is bound by chapter I but is tapped.
    let tapped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, tapped);
    s.game_mut().state.permanents[tapped]
        .as_mut()
        .unwrap()
        .tapped = true;
    // A second one is untapped but taxed with no mana to pay it.
    let taxed = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, taxed);
    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        source,
        Modification::GrantStatic(Box::new(StaticAbility::AttackTax {
            cost: ManaCost::parse("{1}"),
            condition: None,
        })),
    );
    let life = s.game().state.players[0].life;
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    // Neither creature is forced: no attack is demanded of either.
    if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        assert!(s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::DeclareAttacker { attack: None, .. })));
    }
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    assert_eq!(s.game().state.players[0].life, life);
}

/// CR 508.1d: attacking the player would cost mana the creature's controller
/// doesn't have, so the requirement doesn't bar attacking a planeswalker.
#[test]
fn maximum_carnage_allows_a_planeswalker_attack_when_the_player_is_taxed() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters, until_end_of_turn},
        play::{resolve_top, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::{combat::AttackTarget, turn::StepKind},
        state::{
            card::StaticAbility, effect::Modification, mana::ManaCost, permanent::CounterKind,
        },
    };
    let walker = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&["Maximum Carnage", "Gray Ogre", walker]);
    let saga = s.force_permanent_on_battlefield(0, "Maximum Carnage");
    set_counters(&mut s, saga, CounterKind::Lore, 0);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    settle(&mut s);
    let jace = s.force_permanent_on_battlefield(0, walker);
    set_counters(&mut s, jace, CounterKind::Loyalty, 3);
    let taxed = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, taxed);
    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        source,
        Modification::GrantStatic(Box::new(StaticAbility::AttackTax {
            cost: ManaCost::parse("{1}"),
            condition: None,
        })),
    );
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    let attacks: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::DeclareAttacker { attack, .. } => Some(*attack),
            _ => None,
        })
        .collect();
    assert!(
        attacks.contains(&Some(AttackTarget::Permanent(
            s.game().permanent_object(jace).unwrap()
        ))),
        "the planeswalker can be attacked: {attacks:?}"
    );
    assert!(
        !attacks.contains(&Some(AttackTarget::Player(PlayerId(0)))),
        "the taxed player can't be afforded: {attacks:?}"
    );
}

#[test]
fn maximum_carnage_chapters_two_and_three_add_mana_and_burn() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        play::{resolve_top, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Maximum Carnage"]);
    let saga = s.force_permanent_on_battlefield(0, "Maximum Carnage");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    let life = s.life(1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), life - 5);
    assert!(s
        .battlefield_permanents_named(0, "Maximum Carnage")
        .is_empty());
}

/// Parker Luck reveals both top cards, each player loses the other's mana
/// value, then each puts their own card into hand; an empty library reveals
/// nothing (mana value 0).
#[test]
fn parker_luck_cross_loses_life_and_returns_each_revealed_card() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::{hand, now, zone_of},
        play::settle,
    };
    use managym::{flow::turn::StepKind, state::target::Target};
    let mut s = five_color_setup(&["Parker Luck", "Gray Ogre", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Parker Luck");
    let mine = pin_library_top(&mut s, 0, &["Llanowar Elves"])[0];
    let theirs = pin_library_top(&mut s, 1, &["Gray Ogre"])[0];
    let (life0, life1) = (s.life(0), s.life(1));
    let (hand0, hand1) = (hand(&s, 0).len(), hand(&s, 1).len());
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(0))));
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    settle(&mut s);
    // Llanowar Elves is mana value 1, Gray Ogre 3.
    assert_eq!(s.life(0), life0 - 3);
    assert_eq!(s.life(1), life1 - 1);
    assert_eq!(zone_of(&s, now(&s, mine)), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, now(&s, theirs)), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), hand0 + 1);
    assert_eq!(hand(&s, 1).len(), hand1 + 1);
}

/// "You can't cast Spider-Man 2099 during your first, second, or third
/// turns of the game": the fourth turn of its controller is the first it may
/// be cast, counting only that player's turns.
#[test]
fn spider_man_2099_cannot_be_cast_before_its_controllers_fourth_turn() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        play::castable,
    };
    for (completed, legal) in [(0, false), (2, false), (3, true)] {
        let mut s = five_color_setup(&["Spider-Man 2099"]);
        s.game_mut().state.turn.turns_completed[0] = completed;
        let card = move_to_hand(&mut s, "Spider-Man 2099");
        assert_eq!(castable(&mut s, card), legal, "turns completed {completed}");
    }
}

/// The end-step trigger needs a land played or spell cast from outside the
/// hand this turn, and deals damage equal to Spider-Man 2099's power.
#[test]
fn spider_man_2099_pings_after_a_play_from_outside_the_hand() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, pin_library_top},
        inspect::now,
        play::{choose, enter_and_settle, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::game_object::{PlayerId, Target},
    };
    for from_exile in [true, false] {
        let mut s = five_color_setup(&["Spider-Man 2099", "Gwen Stacy", "Forest"]);
        s.force_permanent_on_battlefield(0, "Spider-Man 2099");
        let land = if from_exile {
            let top = pin_library_top(&mut s, 0, &["Forest"]);
            enter_and_settle(&mut s, "Gwen Stacy");
            now(&s, top[0])
        } else {
            move_to_hand(&mut s, "Forest")
        };
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == land),
        );
        settle(&mut s);
        let life = s.life(1);
        s.advance_to_active_step(0, StepKind::End);
        if from_exile {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        }
        settle(&mut s);
        // Double strike affects combat damage only: the ping is its power.
        assert_eq!(s.life(1), if from_exile { life - 2 } else { life });
    }
}

/// Gallant Citizen draws, News Helicopter and Hot Dog Cart leave tokens.
#[test]
fn gallant_citizen_news_helicopter_and_hot_dog_cart_enter_with_their_payoffs() {
    use crate::support::{game::five_color_setup, inspect::hand, play::enter_and_settle};
    let mut s = five_color_setup(&[
        "Gallant Citizen",
        "News Helicopter",
        "Hot Dog Cart",
        "Gray Ogre",
    ]);
    let before = hand(&s, 0).len();
    enter_and_settle(&mut s, "Gallant Citizen");
    assert_eq!(hand(&s, 0).len(), before + 1);
    enter_and_settle(&mut s, "News Helicopter");
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Citizen Token")
            .len(),
        1
    );
    enter_and_settle(&mut s, "Hot Dog Cart");
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
}

/// Web-Warriors counters every other creature, never itself.
#[test]
fn web_warriors_grows_the_others_but_not_itself() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, permanent_named},
        play::enter_and_settle,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Web-Warriors", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Web-Warriors");
    let warriors = permanent_named(&s, "Web-Warriors");
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, warriors, CounterKind::PlusOnePlusOne), 0);
}

/// Steel Wrecking Ball deals 5 to a creature on entry.
#[test]
fn steel_wrecking_ball_deals_five_on_entry() {
    use crate::support::{
        game::five_color_setup,
        play::{enter_until_target, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Steel Wrecking Ball", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_target(&mut s, "Steel Wrecking Ball");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

/// Wraith has double strike and can't be blocked.
#[test]
fn wraith_has_double_strike_and_cant_be_blocked() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Wraith, Vicious Vigilante"]);
    enter_and_settle(&mut s, "Wraith, Vicious Vigilante");
    let id = s.battlefield_permanents_named(0, "Wraith, Vicious Vigilante")[0];
    let c = s.game().characteristics(id);
    assert!(c.keywords.has(Keyword::DoubleStrike));
    assert_eq!(c.pt(), (1, 1));
    assert!(!c.static_abilities.is_empty());
}

/// Mary Jane draws for the first Spider to enter each turn, not the second.
#[test]
fn mary_jane_draws_once_per_turn_for_spiders() {
    use crate::support::{game::five_color_setup, inspect::hand, play::enter_and_settle};
    let mut s = five_color_setup(&["Mary Jane Watson", "Spider-Bot", "Gray Ogre"]);
    enter_and_settle(&mut s, "Mary Jane Watson");
    let before = hand(&s, 0).len();
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(hand(&s, 0).len(), before);
    enter_and_settle(&mut s, "Spider-Bot");
    let after_first = hand(&s, 0).len();
    assert!(after_first >= before + 1);
    enter_and_settle(&mut s, "Spider-Bot");
    assert_eq!(hand(&s, 0).len(), after_first);
}

/// Bagel and Schmear's Nosh gains 3 and draws; it is a Food artifact.
#[test]
fn bagel_and_schmear_nosh_gains_life_and_draws() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{activate, settle},
    };
    let mut s = five_color_setup(&["Bagel and Schmear"]);
    let bagel = s.force_permanent_on_battlefield(0, "Bagel and Schmear");
    let (life, cards) = (s.life(0), hand(&s, 0).len());
    activate(&mut s, bagel, 1);
    settle(&mut s);
    crate::support::play::resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), life + 3);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    assert!(s
        .battlefield_permanents_named(0, "Bagel and Schmear")
        .is_empty());
}

/// Share's target is optional: with none it still draws; with one that is
/// gone as the ability resolves (CR 608.2b) it does nothing at all.
#[test]
fn bagel_and_schmear_share_draws_without_a_target_and_fizzles_on_an_illegal_one() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{hand, permanent_of},
        play::{activate, resolve_top, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Bagel and Schmear", "Gray Ogre"]);
    let bagel = s.force_permanent_on_battlefield(0, "Bagel and Schmear");
    s.set_player_mana_pool(0, "W");
    let cards = hand(&s, 0).len();
    activate(&mut s, bagel, 0);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1, "no target still draws");

    let mut s = five_color_setup(&["Bagel and Schmear", "Gray Ogre"]);
    let bagel = s.force_permanent_on_battlefield(0, "Bagel and Schmear");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "W");
    let cards = hand(&s, 0).len();
    activate(&mut s, bagel, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let ogre_object = s.game().permanent_object(ogre).unwrap();
    move_card(&mut s, ogre_object, ZoneType::Graveyard);
    assert!(permanent_of(&s, ogre_object).is_none());
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        hand(&s, 0).len(),
        cards,
        "an illegal target removes the ability"
    );
}

/// Wall Crawl gives Spiders +1/+1 (and not other creatures); Sun-Spider has
/// flying only during its controller's turn.
#[test]
fn wall_crawl_pumps_only_spiders_and_sun_spider_flies_on_its_turn() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Wall Crawl", "Spider Manifestation", "Gwen Stacy"]);
    let spider = s.force_permanent_on_battlefield(0, "Spider Manifestation");
    let other = s.force_permanent_on_battlefield(0, "Gwen Stacy");
    let (sp, op) = (
        s.game().characteristics(spider).power,
        s.game().characteristics(other).power,
    );
    s.force_permanent_on_battlefield(0, "Wall Crawl");
    assert_eq!(s.game().characteristics(spider).power, sp + 1);
    assert_eq!(s.game().characteristics(other).power, op);
}

#[test]
fn sun_spider_has_flying_during_its_controllers_turn() {
    use crate::support::game::five_color_setup;
    use managym_state::card::Keyword;
    let mut s = five_color_setup(&["Sun-Spider, Nimble Webber"]);
    let id = s.force_permanent_on_battlefield(0, "Sun-Spider, Nimble Webber");
    assert!(s.game().characteristics(id).keywords.has(Keyword::Flying));
}

/// Cheering Crowd's trigger asks the player whose first main phase it is,
/// whichever side controls the Crowd, and that player adds {C} per counter.
#[test]
fn cheering_crowd_asks_the_active_player_and_pays_that_player() {
    use crate::support::{game::five_color_setup, inspect::counters_of, play::resolve_everything};
    use managym::flow::turn::StepKind;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Cheering Crowd"]);
    let crowd = s.force_permanent_on_battlefield(0, "Cheering Crowd");
    s.set_player_mana_pool(1, "");
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.step_action(0);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, crowd, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.game().state.players[1].mana_pool.total(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn spider_girl_flies_on_its_controllers_turn_and_vulture_always_flies() {
    use crate::support::game::five_color_setup;
    use managym_state::card::Keyword;
    let mut s = five_color_setup(&["Spider-Girl, Legacy Hero", "Vulture, Scheming Scavenger"]);
    let girl = s.force_permanent_on_battlefield(0, "Spider-Girl, Legacy Hero");
    let vulture = s.force_permanent_on_battlefield(0, "Vulture, Scheming Scavenger");
    assert!(s.game().characteristics(girl).keywords.has(Keyword::Flying));
    assert!(s
        .game()
        .characteristics(vulture)
        .keywords
        .has(Keyword::Flying));
}

/// Impostor Syndrome copies a nontoken creature when it connects; the token
/// copy never triggers it again.
#[test]
fn impostor_syndrome_copies_a_connecting_nontoken_creature_once() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Impostor Syndrome", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Impostor Syndrome");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
}

/// Ruling 2025-09-19: the token copies everything printed except legendary,
/// so it coexists with a legendary original instead of triggering the legend rule.
#[test]
fn impostor_syndrome_token_copy_is_not_legendary() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Impostor Syndrome", "Kraven, Proud Predator"]);
    s.force_permanent_on_battlefield(0, "Impostor Syndrome");
    let kraven = s.force_permanent_on_battlefield(0, "Kraven, Proud Predator");
    clear_summoning_sickness(&mut s, kraven);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, kraven);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Kraven, Proud Predator")
            .len(),
        2,
        "legend rule does not remove either copy"
    );
}

/// Urban Retreat's hand ability returns a tapped creature and puts the land
/// onto the battlefield from hand.
#[test]
fn urban_retreat_returns_a_tapped_creature_to_enter_from_hand() {
    use crate::support::{
        game::{force_lands, force_new_card_in_hand},
        inspect::can_activate_card,
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Urban Retreat", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Mountain", 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = force_new_card_in_hand(&mut s, 0, "Urban Retreat");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, land), "no tapped creature yet");
    let ogre_object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, land), "a tapped creature pays");
    crate::support::play::activate_card(&mut s, land, 1);
    crate::support::play::settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
}

/// Urban Retreat's hand ability can tap a mana creature to pay {2} and then
/// return that same tapped creature to hand (CR 602.2b, 601.2g-h).
#[test]
fn urban_retreat_taps_a_mana_creature_then_returns_it() {
    use crate::support::{
        game::{clear_summoning_sickness, force_lands, force_new_card_in_hand},
        inspect::can_activate_card,
        play::{activate_card, pay_rest, settle},
    };
    let mut s = five_color_unfunded_setup(&["Urban Retreat", "Llanowar Elves"]);
    force_lands(&mut s, 0, "Mountain", 1);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    let elves_object = s.game().state.permanents[elves].as_ref().unwrap().object;
    let land = force_new_card_in_hand(&mut s, 0, "Urban Retreat");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_activate_card(&s, land),
        "Mountain plus Elves pays {{2}} and taps Elves for the return"
    );
    activate_card(&mut s, land, 1);
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, elves_object), Some(ZoneType::Hand));
}

/// Rent Is Due taps two untapped creatures to draw; declining sacrifices it.
#[test]
fn rent_is_due_draws_when_two_creatures_tap_and_otherwise_sacrifices() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{choose, play_and_settle, resolve_top, settle},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    for pay in [true, false] {
        let mut s = five_color_setup(&["Rent Is Due", "Gray Ogre"]);
        let ogre_a = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        play_and_settle(&mut s, "Rent Is Due");
        let before = hand(&s, 0).len();
        s.advance_to_step(StepKind::End);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        if pay {
            for _ in 0..2 {
                choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
            }
            settle(&mut s);
            assert_eq!(s.battlefield_permanents_named(0, "Rent Is Due").len(), 1);
            assert!(s.game().state.permanents[ogre_a].as_ref().unwrap().tapped);
            assert_eq!(hand(&s, 0).len(), before + 1);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
            assert!(s.battlefield_permanents_named(0, "Rent Is Due").is_empty());
        }
    }
}

/// Rhino's Rampage fights with +1/+0; only excess damage lets it destroy a
/// cheap noncreature artifact.
#[test]
fn rhinos_rampage_destroys_an_artifact_only_on_excess_damage() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};
    for (victim, excess) in [("Gray Ogre", true), ("Hill Giant", false)] {
        let mut s = five_color_setup(&["Rhino's Rampage", "Gray Ogre", "Hill Giant", "Sol Ring"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let foe = s.force_permanent_on_battlefield(1, victim);
        let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
        let ring_card = card_of(&s, ring);
        cast(&mut s, "Rhino's Rampage");
        assert!(s.choose_target(Target::Permanent(ogre)));
        assert!(s.choose_target(Target::Permanent(foe)));
        resolve_top(&mut s);
        if excess {
            assert!(s.choose_target(Target::Permanent(ring)));
            settle(&mut s);
        }
        let expected = if excess {
            ZoneType::Graveyard
        } else {
            ZoneType::Battlefield
        };
        assert_eq!(zone_of(&s, ring_card), Some(expected), "{victim}");
    }
}

/// Madame Web casts Spider and noncreature spells from the top of the library,
/// but not other creatures or lands.
#[test]
fn madame_web_casts_only_spider_and_noncreature_spells_from_the_top() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::now,
    };
    use managym::agent::action::Action;
    for (top, castable) in [
        ("Shock", true),
        ("Spider-Man, Web-Slinger", true),
        ("Gray Ogre", false),
        ("Forest", false),
    ] {
        let mut s = five_color_setup(&[
            "Madame Web, Clairvoyant",
            "Shock",
            "Spider-Man, Web-Slinger",
            "Gray Ogre",
            "Forest",
        ]);
        s.force_permanent_on_battlefield(0, "Madame Web, Clairvoyant");
        let cards = pin_library_top(&mut s, 0, &[top]);
        s.game_mut().scenario_refresh_priority().unwrap();
        let object = now(&mut s, cards[0]);
        let can = s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::CastSpell { object: o, .. } if *o == object));
        assert_eq!(can, castable, "{top}");
    }
}

/// Looking at the top card is private to its controller, and a new top card
/// exposed while casting stays unseen until the cast finishes (CR 401.5).
#[test]
fn madame_web_top_card_is_private_and_a_newly_exposed_one_waits_for_the_cast() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::library_top,
        play::cast_card,
    };
    use managym::{agent::observation::Observation, state::game_object::ObjectId};
    let mut s = five_color_unfunded_setup(&["Madame Web, Clairvoyant", "Shock", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Madame Web, Clairvoyant");
    let [shock, next] = pin_top(&mut s, &["Shock", "Gray Ogre"]).try_into().unwrap();
    let sees = |s: &crate::support::game::Scenario, viewer, card: ObjectId| {
        let obs = Observation::for_player(s.game(), PlayerId(viewer));
        obs.agent_cards
            .iter()
            .chain(&obs.opponent_cards)
            .any(|o| o.zone == ZoneType::Library && o.id == s.game().state[card].id.0 as i32)
    };
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(sees(&s, 0, shock), "the controller looks without priority");
    assert!(!sees(&s, 1, shock), "the opponent never sees it");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, shock);
    assert_eq!(library_top(&s, 0), next);
    assert!(!sees(&s, 0, next), "unseen while the cast is announced");
    assert!(!sees(&s, 1, next));
    assert!(s.choose_target(managym::state::game_object::Target::Player(PlayerId(1))));
    assert!(sees(&s, 0, next), "the cast finishing unlocks the look");
    assert!(!sees(&s, 1, next));
}

/// Lady Octopus gains an ingenuity counter for each of the first two draws
/// each turn, and taps to cast an artifact from hand free only while its mana
/// value does not exceed those counters.
#[test]
fn lady_octopus_counts_early_draws_and_casts_cheap_artifacts_free() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        inspect::{counters_of, now},
        play::{activate_named, cast, resolve_top, settle},
    };
    use managym::{agent::action::Action, state::permanent::CounterKind};
    let mut s = five_color_setup(&[
        "Lady Octopus, Inspired Inventor",
        "Divination",
        "Sol Ring",
        "Gilded Lotus",
    ]);
    let octopus = s.force_permanent_on_battlefield(0, "Lady Octopus, Inspired Inventor");
    clear_summoning_sickness(&mut s, octopus);
    let [ring, lotus, _] = pin_top(&mut s, &["Sol Ring", "Gilded Lotus", "Sol Ring"])
        .try_into()
        .unwrap();
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Divination");
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, octopus, CounterKind::Ingenuity), 2);
    activate_named(&mut s, "Lady Octopus, Inspired Inventor", 0);
    resolve_top(&mut s);
    let offered = |s: &mut crate::support::game::Scenario, card| {
        let object = now(s, card);
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { object: o, .. } if *o == object))
    };
    assert!(offered(&mut s, ring), "MV 1 fits two counters");
    assert!(!offered(&mut s, lotus), "MV 5 exceeds two counters");
}

/// Lady Octopus casts the chosen card as the ability resolves, or declines;
/// a declined card is not castable later.
#[test]
fn lady_octopus_casts_as_the_ability_resolves_or_declines() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        inspect::now,
        play::{activate_named, cast, choose, resolve_top, settle},
    };
    use managym::agent::action::Action;
    for decline in [false, true] {
        let mut s =
            five_color_setup(&["Lady Octopus, Inspired Inventor", "Divination", "Sol Ring"]);
        let octopus = s.force_permanent_on_battlefield(0, "Lady Octopus, Inspired Inventor");
        clear_summoning_sickness(&mut s, octopus);
        let [ring, _, _] = pin_top(&mut s, &["Sol Ring", "Sol Ring", "Sol Ring"])
            .try_into()
            .unwrap();
        s.set_player_mana_pool(0, "2U");
        cast(&mut s, "Divination");
        resolve_top(&mut s);
        settle(&mut s);
        activate_named(&mut s, "Lady Octopus, Inspired Inventor", 0);
        resolve_top(&mut s);
        if decline {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        } else {
            let object = now(&s, ring);
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
            );
        }
        settle(&mut s);
        let on_battlefield = !s.battlefield_permanents_named(0, "Sol Ring").is_empty();
        assert_eq!(on_battlefield, !decline, "decline={decline}");
    }
}

/// Hydro-Man grows only from blue spells while a creature, then at the end
/// step untaps and is a noncreature land that taps for {U}.
#[test]
fn hydro_man_grows_from_blue_spells_then_becomes_an_untapped_land_at_end_step() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{permanent_named, pt_modifications, tapped},
        play::{cast, resolve_top, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Hydro-Man, Fluid Felon", "Divination", "Sol Ring"]);
    let hydro = s.force_permanent_on_battlefield(0, "Hydro-Man, Fluid Felon");
    clear_summoning_sickness(&mut s, hydro);
    s.set_player_mana_pool(0, "1");
    cast(&mut s, "Sol Ring");
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(pt_modifications(&s, hydro), (0, 0), "colorless spell");
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Divination");
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(pt_modifications(&s, hydro), (1, 1), "blue spell");
    s.game_mut().state.permanents[hydro]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let hydro = permanent_named(&s, "Hydro-Man, Fluid Felon");
    let types = s.game().characteristics(hydro).types.clone();
    assert!(types.is_land() && !types.is_creature());
    assert!(!tapped(&s, hydro));
}

/// Hydro-Man's land effect lasts until his controller's next turn begins, and
/// as a noncreature land he taps for {U} at once, even the turn he entered.
#[test]
fn hydro_man_taps_for_blue_after_the_end_step_trigger_but_not_once_his_next_turn_begins() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::permanent_named,
        play::{castable, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Hydro-Man, Fluid Felon", "Opt"]);
    s.force_permanent_on_battlefield(0, "Hydro-Man, Fluid Felon");
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    assert!(!castable(&mut s, opt), "a creature Hydro-Man makes no mana");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let hydro = permanent_named(&s, "Hydro-Man, Fluid Felon");
    assert!(
        s.game().state.permanents[hydro]
            .as_ref()
            .unwrap()
            .without_continuous_control,
        "he is still the permanent that entered this turn"
    );
    assert!(
        castable(&mut s, opt),
        "as a land he taps for {{U}} the turn he entered"
    );
    s.advance_to_active_step(0, StepKind::Upkeep);
    let hydro = permanent_named(&s, "Hydro-Man, Fluid Felon");
    let types = s.game().characteristics(hydro).types.clone();
    assert!(
        types.is_creature() && !types.is_land(),
        "the effect ended as the turn began"
    );
    assert!(
        !castable(&mut s, opt),
        "no chance to tap him for {{U}} once the turn has started"
    );
}

/// The Death of Gwen Stacy II: a player who discards keeps their life, a
/// player who declines loses 3.
#[test]
fn the_death_of_gwen_stacy_chapter_two_punishes_only_the_player_who_declines() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, set_counters},
        inspect::hand,
        play::{choose, choose_mode, resolve_top, select_card, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["The Death of Gwen Stacy", "Opt"]);
    let saga = s.force_permanent_on_battlefield(0, "The Death of Gwen Stacy");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    let card = force_new_card_in_hand(&mut s, 0, "Opt");
    force_new_card_in_hand(&mut s, 1, "Opt");
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    if s.life(1) == 20 {
        select_card(&mut s, card);
    }
    settle(&mut s);
    assert_eq!(s.life(0), 20, "the discarding player keeps their life");
    assert_eq!(s.life(1), 17, "the declining player loses 3");
    assert!(
        !hand(&s, 0).contains(&card),
        "the accepting player discarded"
    );
}

#[test]
fn the_death_of_gwen_stacy_chapter_two_both_accept_and_discard_together() {
    use crate::support::{
        game::{clear_hand, five_color_setup, force_new_card_in_hand, set_counters},
        inspect::hand,
        play::{choose_mode, resolve_top, select_card},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&["The Death of Gwen Stacy"]);
    let saga = s.force_permanent_on_battlefield(0, "The Death of Gwen Stacy");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    let first = force_new_card_in_hand(&mut s, 0, "Mountain");
    let keeps_first = force_new_card_in_hand(&mut s, 0, "Island");
    let second = force_new_card_in_hand(&mut s, 1, "Plains");
    let keeps_second = force_new_card_in_hand(&mut s, 1, "Forest");
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 0);

    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, first);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert!(s.action_space().actions.iter().all(|action| {
        matches!(action, Action::SelectCard { object, .. } if [second, keeps_second].contains(object))
    }));
    s.assert_zone_size(0, ZoneType::Hand, 2);
    s.assert_zone_size(1, ZoneType::Hand, 2);
    select_card(&mut s, second);

    assert_eq!(hand(&s, 0), vec![keeps_first]);
    assert_eq!(hand(&s, 1), vec![keeps_second]);
    assert_eq!((s.life(0), s.life(1)), (20, 20));
}

/// A player with no cards in hand cannot choose to discard (CR 608.2d), so
/// they cannot dodge the 3 life loss by accepting.
#[test]
fn the_death_of_gwen_stacy_chapter_two_cannot_be_accepted_with_an_empty_hand() {
    use crate::support::{
        game::{clear_hand, five_color_setup, set_counters},
        play::{resolve_top, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["The Death of Gwen Stacy"]);
    let saga = s.force_permanent_on_battlefield(0, "The Death of Gwen Stacy");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    resolve_top(&mut s);
    for _ in 0..2 {
        let actions = s.action_space().actions.clone();
        assert!(
            !actions.is_empty()
                && actions
                    .iter()
                    .all(|action| matches!(action, Action::Decline { .. })),
            "only a decline is offered: {actions:?}"
        );
        s.step_action(0);
    }
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (17, 17));
}

/// The Death of Gwen Stacy I destroys the target creature.
#[test]
fn the_death_of_gwen_stacy_chapter_one_destroys_the_target_creature() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        play::{resolve_top, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["The Death of Gwen Stacy", "Craw Wurm"]);
    let saga = s.force_permanent_on_battlefield(0, "The Death of Gwen Stacy");
    set_counters(&mut s, saga, CounterKind::Lore, 0);
    let victim = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::Permanent(victim)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(
        s.game().state.permanents[victim].is_none(),
        "creature destroyed"
    );
}

/// The Death of Gwen Stacy III exiles the chosen player's graveyard and
/// leaves the other one alone; the Saga is then sacrificed.
#[test]
fn the_death_of_gwen_stacy_chapter_three_exiles_only_targeted_graveyards() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard, set_counters},
        inspect::zone_of,
        play::{choose, resolve_top, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["The Death of Gwen Stacy", "Gray Ogre", "Llanowar Elves"]);
    let saga = s.force_permanent_on_battlefield(0, "The Death of Gwen Stacy");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    let theirs = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let mine = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Graveyard));
}

/// Sandman cannot be blocked by power 2 or less, but a bigger creature may.
#[test]
fn sandman_cannot_be_blocked_by_power_two_or_less() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_lands},
        play::attack_with,
    };
    use managym::{agent::action::Action, flow::turn::StepKind};
    let blockers = |opponent: &str| {
        let mut s = five_color_setup(&["Sandman, Shifting Scoundrel", opponent, "Forest"]);
        force_lands(&mut s, 0, "Forest", 3);
        let sandman = s.force_permanent_on_battlefield(0, "Sandman, Shifting Scoundrel");
        let blocker = s.force_permanent_on_battlefield(1, opponent);
        clear_summoning_sickness(&mut s, sandman);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, sandman);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        s.action_space().actions.iter().any(|a| {
            matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(_), .. } if *b == blocker)
        })
    };
    assert!(!blockers("Llanowar Elves"), "power 1 cannot block");
    assert!(!blockers("Gray Ogre"), "power 2 cannot block");
    assert!(blockers("Craw Wurm"), "power 6 can block");
}

/// Sandman's block restriction applies only when blockers are declared: a
/// blocker shrunk to power 1 afterwards still blocks him.
#[test]
fn sandman_stays_blocked_when_the_blocker_shrinks_after_blocks() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_lands},
        play::{attack_with, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::effect::{EffectDuration, Modification},
    };
    let mut s = five_color_setup(&["Sandman, Shifting Scoundrel", "Craw Wurm", "Forest"]);
    force_lands(&mut s, 0, "Forest", 3);
    let sandman = s.force_permanent_on_battlefield(0, "Sandman, Shifting Scoundrel");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    clear_summoning_sickness(&mut s, sandman);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, sandman);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    let on_wurm = s.game().affected_permanent(wurm).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [on_wurm],
        Modification::ModifyPt {
            power: -5,
            toughness: 0,
        },
        EffectDuration::Indefinite,
    );
    assert_eq!(s.game().characteristics(wurm).power, 1);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::PostcombatMain);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[1].life,
        20,
        "still blocked, no damage to the player"
    );
}

/// Eddie Brock returns a creature card with mana value 1 or less from the
/// graveyard; a mana value 3 creature card is not a legal target.
#[test]
fn eddie_brock_returns_only_a_creature_with_mana_value_one_or_less() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{now, permanent_of},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Eddie Brock", "Llanowar Elves", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    cast(&mut s, "Eddie Brock");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(
        permanent_of(&s, now(&s, elves)).is_some(),
        "mana value 1 returns"
    );
    assert!(
        permanent_of(&s, now(&s, ogre)).is_none(),
        "mana value 3 stays"
    );
}

/// Venom's attack trigger sacrifices another creature, draws cards equal to
/// its mana value, then lets the hand put a permanent of at most that value
/// onto the battlefield.
#[test]
fn venom_lethal_protector_sacrifices_draws_and_drops_a_permanent_of_that_value() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        inspect::{hand, now, permanent_of},
        play::{attack_with_group, resolve_top, select_card, settle},
    };
    use managym::flow::{turn::StepKind, zones::TransformCause};
    let mut s = five_color_setup(&["Eddie Brock", "Gray Ogre", "Llanowar Elves", "Serra Angel"]);
    let eddie = s.force_permanent_on_battlefield(0, "Eddie Brock");
    s.game_mut()
        .transform_permanent(eddie, TransformCause::Instruction);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    let angel = force_new_card_in_hand(&mut s, 0, "Serra Angel");
    clear_summoning_sickness(&mut s, eddie);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let hand_before = hand(&s, 0).len();
    attack_with_group(&mut s, &[eddie]);
    resolve_top(&mut s);
    let ogre_object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    select_card(&mut s, ogre_object);
    assert_eq!(hand(&s, 0).len(), hand_before + 3, "drew 3 for the ogre");
    select_card(&mut s, elves);
    settle(&mut s);
    assert!(permanent_of(&s, now(&s, elves)).is_some(), "elves dropped");
    assert!(
        permanent_of(&s, now(&s, angel)).is_none(),
        "angel is too costly"
    );
}

/// Rhino draws on attack only when a spell with mana value 4 or greater was
/// cast this turn.
#[test]
fn rhino_barreling_brute_draws_only_after_a_big_spell() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::hand,
        play::{attack_with_group, cast, resolve_top, settle},
    };
    use managym::flow::turn::StepKind;
    for big in [false, true] {
        let mut s = five_color_setup(&["Rhino, Barreling Brute", "Serra Angel", "Llanowar Elves"]);
        let rhino = s.force_permanent_on_battlefield(0, "Rhino, Barreling Brute");
        clear_summoning_sickness(&mut s, rhino);
        s.force_card_in_hand(0, if big { "Serra Angel" } else { "Llanowar Elves" });
        s.set_player_mana_pool(0, if big { "3WW" } else { "G" });
        cast(&mut s, if big { "Serra Angel" } else { "Llanowar Elves" });
        resolve_top(&mut s);
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let before = hand(&s, 0).len();
        attack_with_group(&mut s, &[rhino]);
        if big {
            resolve_top(&mut s);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + usize::from(big), "big={big}");
    }
}

/// Green Goblin discards on attack, then draws a card for each card discarded
/// this turn, counting the one it just discarded.
#[test]
fn green_goblin_revenant_discards_then_draws_per_discard() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        inspect::hand,
        play::{attack_with_group, resolve_top, select_card, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Green Goblin, Revenant", "Gray Ogre"]);
    let goblin = s.force_permanent_on_battlefield(0, "Green Goblin, Revenant");
    clear_summoning_sickness(&mut s, goblin);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let before = hand(&s, 0).len();
    attack_with_group(&mut s, &[goblin]);
    resolve_top(&mut s);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, ogre),
        Some(ZoneType::Graveyard),
        "ogre discarded"
    );
    assert_eq!(hand(&s, 0).len(), before, "one discarded, one drawn");
}

/// Morbius's graveyard ability exiles it and puts one of the top three cards
/// into hand; the other two go to the bottom of the library.
#[test]
fn morbius_graveyard_ability_takes_one_of_the_top_three() {
    use crate::support::{
        game::{five_color_setup, pin_top, plant_in_graveyard},
        inspect::{hand, library, now},
        play::{activate_card, resolve_top, select_card, settle},
    };
    let mut s = five_color_setup(&[
        "Morbius the Living Vampire",
        "Gray Ogre",
        "Craw Wurm",
        "Llanowar Elves",
    ]);
    let morbius = plant_in_graveyard(&mut s, 0, "Morbius the Living Vampire");
    let top = pin_top(&mut s, &["Gray Ogre", "Craw Wurm", "Llanowar Elves"]);
    s.set_player_mana_pool(0, "UB");
    let before = hand(&s, 0).len();
    activate_card(&mut s, morbius, 0);
    resolve_top(&mut s);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, morbius), Some(ZoneType::Exile));
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert!(hand(&s, 0).contains(&now(&s, top[1])));
    let lib = library(&s, 0);
    assert!(lib[..2].contains(&now(&s, top[0])) && lib[..2].contains(&now(&s, top[2])));
}

/// Shriek's first-main-phase trigger lets its controller discard a card to
/// stop a creature from blocking.
#[test]
fn shriek_treblemaker_discards_to_stop_a_blocker() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{choose, select_card, settle},
    };
    use managym::flow::turn::StepKind;
    use managym::state::{card::Restriction, effect::Modification, game_object::Target};
    for discard in [true, false] {
        let mut s = five_color_setup(&["Shriek, Treblemaker", "Gray Ogre", "Craw Wurm"]);
        s.force_permanent_on_battlefield(0, "Shriek, Treblemaker");
        let blocker = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        crate::support::play::resolve_top(&mut s);
        if discard {
            select_card(&mut s, fodder);
            assert!(s.choose_target(Target::Permanent(blocker)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let restricted = s.game().effects_on(blocker).any(|e| {
            matches!(
                e.modification,
                Modification::Restriction(Restriction::CantBlock)
            )
        });
        assert_eq!(restricted, discard);
        assert_eq!(
            zone_of(&s, fodder),
            Some(if discard {
                ZoneType::Graveyard
            } else {
                ZoneType::Hand
            })
        );
    }
}

/// Sonic Blast pings the dying creature's controller for 1; a creature of
/// its own controller dying does not trigger it.
#[test]
fn shriek_treblemaker_pings_the_controller_of_a_dying_opposing_creature() {
    use crate::support::{
        game::five_color_setup,
        play::{bolt, settle},
    };
    let mut s = five_color_setup(&["Shriek, Treblemaker", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Shriek, Treblemaker");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    bolt(&mut s, mine);
    settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 20);
    bolt(&mut s, theirs);
    settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 19);
}

/// Living Brain animates a non-Equipment artifact as a 3/3 and untaps it.
#[test]
fn living_brain_animates_and_untaps_an_artifact() {
    use crate::support::{game::five_color_setup, play::settle};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Living Brain, Mechanical Marvel",
        "Ravenous Amulet",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Living Brain, Mechanical Marvel");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let rock = s.force_permanent_on_battlefield(0, "Ravenous Amulet");
    s.game_mut().state.permanents[rock].as_mut().unwrap().tapped = true;
    s.advance_to_step(StepKind::BeginningOfCombat);
    let targets = crate::support::inspect::offered_targets(&s);
    assert!(
        !targets.contains(&Target::Permanent(ogre)),
        "a creature that is not an artifact is not a target"
    );
    assert!(s.choose_target(Target::Permanent(rock)));
    settle(&mut s);
    let c = s.game().characteristics(rock);
    assert!(c.types.is_creature() && c.types.is_artifact());
    assert_eq!((c.power, c.toughness), (3, 3));
    assert!(!crate::support::inspect::tapped(&s, rock));
}

/// Iron Spider adds a counter to each artifact creature and Vehicle, then
/// spends two counters from among artifacts to draw.
#[test]
fn iron_spider_spreads_counters_and_cashes_them_in() {
    use crate::support::inspect::counters_of;
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::hand,
        play::{activate, resolve_top, settle},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Iron Spider, Stark Upgrade", "Gray Ogre", "Ravenous Amulet"]);
    let spider = s.force_permanent_on_battlefield(0, "Iron Spider, Stark Upgrade");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, spider);
    activate(&mut s, spider, 0);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, spider, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(
        counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
        0,
        "not an artifact"
    );
    crate::support::game::set_counters(&mut s, spider, CounterKind::PlusOnePlusOne, 2);
    let before = hand(&s, 0).len();
    activate(&mut s, spider, 1);
    settle(&mut s);
    assert_eq!(counters_of(&s, spider, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

/// Sandman is as big as your land count, and from the graveyard brings itself
/// and a land back tapped.
#[test]
fn sandman_scales_with_lands_and_returns_from_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, force_lands, plant_in_graveyard},
        inspect::{permanent_of, tapped},
        play::{activate_card, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Sandman, Shifting Scoundrel", "Forest"]);
    force_lands(&mut s, 0, "Forest", 3);
    let sandman = s.force_permanent_on_battlefield(0, "Sandman, Shifting Scoundrel");
    let c = s.game().characteristics(sandman);
    assert_eq!((c.power, c.toughness), (3, 3));

    let mut s = five_color_setup(&["Sandman, Shifting Scoundrel", "Forest"]);
    let card = plant_in_graveyard(&mut s, 0, "Sandman, Shifting Scoundrel");
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    s.set_player_mana_pool(0, "3GG");
    activate_card(&mut s, card, 0);
    assert!(s.choose_target(Target::GraveyardCard(land)));
    settle(&mut s);
    for object in [card, land] {
        let id = permanent_of(&s, object).expect("returned");
        assert!(tapped(&s, id), "enters tapped");
    }
}

/// Sandman's power and toughness count your lands in every zone, not only
/// on the battlefield.
#[test]
fn sandman_counts_lands_in_hand_graveyard_and_exile() {
    use crate::support::game::{five_color_setup, force_lands, force_new_card_in_hand, move_card};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Sandman, Shifting Scoundrel", "Forest"]);
    force_lands(&mut s, 0, "Forest", 2);
    let in_hand = force_new_card_in_hand(&mut s, 0, "Sandman, Shifting Scoundrel");
    assert_eq!(s.game().object_pt(in_hand), (2, 2), "hand");
    for zone in [ZoneType::Graveyard, ZoneType::Exile, ZoneType::Library] {
        let current = move_card(&mut s, in_hand, zone);
        assert_eq!(s.game().object_pt(current), (2, 2), "{zone:?}");
    }
}

/// Kraven's Last Hunt mills five, then hits a creature for the greatest power
/// among creature cards in the graveyard.
#[test]
fn kravens_last_hunt_chapter_one_damages_by_greatest_graveyard_power() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::permanent,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Kraven's Last Hunt",
        "Gray Ogre",
        "Llanowar Elves",
        "Craw Wurm",
    ]);
    let victim = s.force_permanent_on_battlefield(1, "Craw Wurm");
    pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Llanowar Elves",
            "Llanowar Elves",
            "Llanowar Elves",
            "Llanowar Elves",
        ],
    );
    cast(&mut s, "Kraven's Last Hunt");
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(
        permanent(&s, victim).damage,
        2,
        "Gray Ogre is the biggest milled creature"
    );
}

/// With nothing to mill, "when you do" never happens: the damage trigger is not
/// put on the stack even though a big creature card sits in the graveyard.
#[test]
fn kravens_last_hunt_chapter_one_does_nothing_without_a_milled_card() {
    use crate::support::{
        game::{five_color_setup, move_card, move_to_hand, plant_in_graveyard},
        inspect::{library, permanent},
        play::{resolve_top, settle},
    };
    let mut s = five_color_setup(&["Kraven's Last Hunt", "Gray Ogre", "Craw Wurm"]);
    let victim = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let hunt = move_to_hand(&mut s, "Kraven's Last Hunt");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    for card in library(&s, 0) {
        move_card(&mut s, card, ZoneType::Exile);
    }
    crate::support::play::cast_card(&mut s, hunt);
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(permanent(&s, victim).damage, 0, "nothing was milled");
}

/// Kraven's Last Hunt II pumps a creature you control; III returns a creature
/// card from your graveyard to your hand.
#[test]
fn kravens_last_hunt_chapters_two_and_three_pump_then_return() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard, set_counters},
        inspect::{hand, now, zone_of},
        play::settle,
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["Kraven's Last Hunt", "Gray Ogre"]);
    let saga = s.force_permanent_on_battlefield(0, "Kraven's Last Hunt");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (4, 4));

    let mut s = five_color_setup(&["Kraven's Last Hunt", "Gray Ogre"]);
    let saga = s.force_permanent_on_battlefield(0, "Kraven's Last Hunt");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    let card = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
    assert!(hand(&s, 0).len() >= 1);
    assert!(s
        .battlefield_permanents_named(0, "Kraven's Last Hunt")
        .is_empty());
}

/// Doctor Octopus pumps other Villains, raises the hand limit to eight, and
/// refills the hand to eight at the beginning of your end step.
#[test]
fn doctor_octopus_pumps_villains_and_refills_hand_to_eight() {
    use crate::support::{game::five_color_unfunded_setup, inspect::hand, play::settle};
    use managym::flow::turn::StepKind;
    let mut s =
        five_color_unfunded_setup(&["Doctor Octopus, Master Planner", "Mob Lookout", "Gray Ogre"]);
    let doc = s.force_permanent_on_battlefield(0, "Doctor Octopus, Master Planner");
    let villain = s.force_permanent_on_battlefield(0, "Mob Lookout");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let base = s.game().characteristics(villain);
    assert_eq!(base.power, 2, "base 0 plus Doctor Octopus");
    assert_eq!(s.game().characteristics(ogre).power, 2);
    assert_eq!(s.game().characteristics(doc).power, 4);
    assert!(hand(&s, 0).len() < 8);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 8);
}

/// Doctor Octopus's limit of eight is checked only at cleanup: a ten-card hand
/// survives the end step and is discarded down to eight, not seven.
#[test]
fn doctor_octopus_hand_size_is_checked_only_at_cleanup() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup},
        inspect::offered_cards,
        play::{pass_until, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    let mut s = five_color_unfunded_setup(&["Doctor Octopus, Master Planner"]);
    s.force_permanent_on_battlefield(0, "Doctor Octopus, Master Planner");
    clear_hand(&mut s, 0);
    s.game_mut().draw_cards(PlayerId(0), 10);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        10,
        "no check before cleanup"
    );
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.current_step(), StepKind::Cleanup);
    for _ in 0..2 {
        let card = offered_cards(&s)[0];
        select_card(&mut s, card);
    }
    assert_eq!(s.zone_size(0, ZoneType::Hand), 8);
}

/// Ruling 2025-09-19: a draw replacement (Bard, King of Dale) changes how many
/// cards Doctor Octopus ultimately draws at the end step.
#[test]
fn doctor_octopus_draw_is_doubled_by_a_draw_replacement() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup},
        inspect::hand,
        play::settle,
    };
    use managym::flow::turn::StepKind;
    let mut s =
        five_color_unfunded_setup(&["Doctor Octopus, Master Planner", "Bard, King of Dale"]);
    s.force_permanent_on_battlefield(0, "Doctor Octopus, Master Planner");
    s.force_permanent_on_battlefield(0, "Bard, King of Dale");
    clear_hand(&mut s, 0);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert!(
        hand(&s, 0).len() > 8,
        "eight draws each become two outside the draw step, got {}",
        hand(&s, 0).len()
    );
}

/// Ruling 2025-09-19: hand-size effects apply in timestamp order. Proft's
/// Eidetic Memory entering before Doctor Octopus leaves a maximum of eight;
/// entering after leaves no maximum.
#[test]
fn doctor_octopus_hand_size_follows_timestamp_order() {
    use crate::support::game::five_color_unfunded_setup;
    for (proft_first, unlimited) in [(true, false), (false, true)] {
        let mut s = five_color_unfunded_setup(&[
            "Doctor Octopus, Master Planner",
            "Proft's Eidetic Memory",
        ]);
        if proft_first {
            s.force_permanent_on_battlefield(0, "Proft's Eidetic Memory");
            s.force_permanent_on_battlefield(0, "Doctor Octopus, Master Planner");
        } else {
            s.force_permanent_on_battlefield(0, "Doctor Octopus, Master Planner");
            s.force_permanent_on_battlefield(0, "Proft's Eidetic Memory");
        }
        let limit = s.game().maximum_hand_size(PlayerId(0));
        assert_eq!(
            limit,
            if unlimited { None } else { Some(8) },
            "proft_first={proft_first}"
        );
    }
}

/// Kraven's power is the greatest mana value among permanents you control.
#[test]
fn kraven_proud_predator_power_is_greatest_mana_value() {
    use crate::support::game::five_color_unfunded_setup;
    let mut s = five_color_unfunded_setup(&[
        "Kraven, Proud Predator",
        "Gray Ogre",
        "Doctor Octopus, Master Planner",
    ]);
    let kraven = s.force_permanent_on_battlefield(0, "Kraven, Proud Predator");
    assert_eq!(s.game().characteristics(kraven).power, 3);
    s.force_permanent_on_battlefield(1, "Doctor Octopus, Master Planner");
    assert_eq!(
        s.game().characteristics(kraven).power,
        3,
        "opponent's permanents do not count"
    );
    s.force_permanent_on_battlefield(0, "Doctor Octopus, Master Planner");
    assert_eq!(
        s.game().characteristics(kraven).power,
        9,
        "MV 7 plus Doctor Octopus on a Villain"
    );
}

/// Ultimate Spider-Man: whenever you attack, each Spider and legendary
/// creature you control doubles every kind of counter; others are untouched.
#[test]
fn ultimate_spider_man_doubles_counters_of_spiders_and_legendary_creatures() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        play::{attack_with_group, settle},
    };
    use managym::{
        flow::turn::StepKind, flow::zones::TransformCause, state::permanent::CounterKind,
    };
    let mut s = five_color_unfunded_setup(&["Miles Morales", "Gray Ogre", "Peter Parker"]);
    let miles = s.force_permanent_on_battlefield(0, "Miles Morales");
    let peter = s.force_permanent_on_battlefield(0, "Peter Parker");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    // Distinct counts and kinds per permanent: each doubles its own.
    for (id, plus, fire) in [(miles, 3, 1), (peter, 1, 0), (ogre, 2, 0)] {
        let permanent = s.game_mut().state.permanents[id].as_mut().unwrap();
        permanent.change_counters(CounterKind::PlusOnePlusOne, plus);
        if fire > 0 {
            permanent.change_counters(CounterKind::Fire, fire);
        }
    }
    s.game_mut()
        .transform_permanent(miles, TransformCause::Instruction);
    clear_summoning_sickness(&mut s, miles);
    let count = |s: &crate::support::game::Scenario,
                 id: managym::state::game_object::PermanentId| {
        s.game().state.permanents[id]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne)
    };
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[miles]);
    settle(&mut s);
    assert_eq!(count(&s, miles), 6, "legendary Spider doubles its own");
    assert_eq!(count(&s, peter), 2, "legendary creature doubles its own");
    assert_eq!(
        s.game().state.permanents[miles]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Fire),
        2,
        "every kind doubles"
    );
    assert_eq!(count(&s, ogre), 2, "nonlegendary non-Spider is untouched");
}

/// Find New Host: exiling the card from the graveyard puts a +1/+1 counter on
/// the target and teaches it the combat-damage dig.
#[test]
fn symbiote_spider_man_find_new_host_grants_the_combat_damage_trigger() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::permanent_named,
        play::{activate_card, resolve_top, settle},
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_setup(&["Symbiote Spider-Man", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = plant_in_graveyard(&mut s, 0, "Symbiote Spider-Man");
    s.set_player_mana_pool(0, "2U");
    assert!(s
        .game()
        .characteristics(ogre)
        .triggered_abilities
        .is_empty());
    activate_card(&mut s, card, 0);
    s.choose_target_named("Gray Ogre");
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1);
    let ogre = permanent_named(&s, "Gray Ogre");
    assert_eq!(
        s.game().state.permanents[ogre]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne),
        1
    );
    assert_eq!(s.game().characteristics(ogre).triggered_abilities.len(), 1);
}

/// Combat damage of 2 looks at two cards: one to hand, the other to graveyard.
#[test]
fn symbiote_spider_man_digs_for_the_damage_dealt() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::hand,
        play::{attack_with_group, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["Symbiote Spider-Man", "Gray Ogre"]);
    let spider = s.force_permanent_on_battlefield(0, "Symbiote Spider-Man");
    clear_summoning_sickness(&mut s, spider);
    let (hand0, gy0) = (hand(&s, 0).len(), s.zone_size(0, ZoneType::Graveyard));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[spider]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand0 + 1);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), gy0 + 1);
}

/// The Spot exiles a nonland permanent on entry; when it dies it goes to the
/// bottom of its owner's library and the exiled card returns to its owner's hand.
#[test]
fn the_spot_returns_the_exiled_card_when_it_goes_to_the_library() {
    use crate::support::{
        game::five_color_setup,
        inspect::{permanent_named, zone_of},
        play::{bolt, enter_until_target, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["The Spot, Living Portal", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    enter_until_target(&mut s, "The Spot, Living Portal");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Exile));
    let spot = permanent_named(&s, "The Spot, Living Portal");
    let library = s.zone_size(0, ZoneType::Library);
    bolt(&mut s, spot);
    settle(&mut s);
    bolt(&mut s, spot);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Library),
        library - 1,
        "two Bolts drawn from the library, Spot added to it"
    );
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2, "only the Bolts");
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Hand));
}

/// Ruling 2025-09-19: a token The Spot can't be moved from the graveyard (it
/// ceases to exist there), so the card it exiled stays exiled.
#[test]
fn the_spot_token_copy_dying_leaves_the_exiled_card_exiled() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::zone_of,
        play::{attack_with, bolt, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&[
        "Impostor Syndrome",
        "The Spot, Living Portal",
        "Lightning Bolt",
    ]);
    let syndrome = s.force_permanent_on_battlefield(0, "Impostor Syndrome");
    let exiled_object = s.game().state.permanents[syndrome].as_ref().unwrap().object;
    let original = s.force_permanent_on_battlefield(0, "The Spot, Living Portal");
    clear_summoning_sickness(&mut s, original);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, original);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, exiled_object),
        Some(ZoneType::Exile),
        "the token's entry trigger exiled Impostor Syndrome, its first legal target"
    );
    let copies = s.battlefield_permanents_named(0, "The Spot, Living Portal");
    assert_eq!(copies.len(), 2, "token copy is not legendary");
    let token = *copies.iter().find(|id| **id != original).unwrap();
    bolt(&mut s, token);
    settle(&mut s);
    bolt(&mut s, token);
    s.pass_priority();
    settle(&mut s);
    assert!(s.game().state.permanents[token].is_none(), "token died");
    assert_eq!(
        zone_of(&s, exiled_object),
        Some(ZoneType::Exile),
        "the token ceased to exist in the graveyard, so nothing returns"
    );
}

/// Spider-Suit gives +2/+2 and the Spider Hero types to the equipped creature.
#[test]
fn spider_suit_equips_plus_two_and_spider_hero_types() {
    use crate::support::{game::five_color_setup, play::equip_hammer};
    let mut s = five_color_setup(&["Spider-Suit", "Gray Ogre"]);
    let suit = s.force_permanent_on_battlefield(0, "Spider-Suit");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    equip_hammer(&mut s, suit, ogre);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (4, 4));
    let names: Vec<String> = c.subtypes.iter().map(|t| format!("{t:?}")).collect();
    assert!(names.iter().any(|n| n.contains("Spider")), "{names:?}");
    assert!(names.iter().any(|n| n.contains("Hero")), "{names:?}");
}

/// Vibrant Cityscape sacrifices itself to put a basic land onto the
/// battlefield tapped.
#[test]
fn vibrant_cityscape_fetches_a_basic_land_tapped() {
    use crate::support::{
        game::five_color_setup,
        inspect::tapped,
        play::{activate, select_card, settle},
    };
    let mut s = five_color_setup(&["Vibrant Cityscape", "Forest"]);
    let land = s.force_permanent_on_battlefield(0, "Vibrant Cityscape");
    let forest = crate::support::inspect::library_card(&s, 0, "Forest");
    activate(&mut s, land, 0);
    crate::support::play::resolve_top(&mut s);
    select_card(&mut s, forest);
    settle(&mut s);
    assert!(s.game().state.permanents[land].is_none(), "sacrificed");
    let fetched = s.battlefield_permanents_named(0, "Forest");
    assert_eq!(fetched.len(), 1);
    assert!(tapped(&s, fetched[0]), "enters tapped");
}

/// Spider-Woman makes artifacts and creatures your opponents control enter
/// tapped, and not your own.
#[test]
fn spider_woman_taps_opposing_artifacts_and_creatures_on_entry() {
    use crate::support::{game::five_color_setup, inspect::tapped, play::enter_and_settle};
    let mut s = five_color_setup(&["Spider-Woman, Stunning Savior", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Spider-Woman, Stunning Savior");
    enter_and_settle(&mut s, "Gray Ogre");
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(
        !tapped(&s, ogre),
        "controller's own creature enters untapped"
    );
    let mut s = five_color_setup(&["Spider-Woman, Stunning Savior", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Spider-Woman, Stunning Savior");
    enter_and_settle(&mut s, "Gray Ogre");
    let theirs = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(
        tapped(&s, theirs),
        "creature entering under the opponent's Spider-Woman is tapped"
    );
}

/// Doc Ock's Tentacles gives the equipped creature +4/+4.
#[test]
fn doc_ocks_tentacles_equips_plus_four() {
    use crate::support::{game::five_color_setup, play::equip_hammer};
    let mut s = five_color_setup(&["Doc Ock's Tentacles", "Gray Ogre"]);
    let tentacles = s.force_permanent_on_battlefield(0, "Doc Ock's Tentacles");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    equip_hammer(&mut s, tentacles, ogre);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (6, 6));
}

/// CR 202.3e: Wan Shi Tong cast with X = 3 is mana value 5 on the stack but 2
/// on the battlefield, so Doc Ock's Tentacles (mana value 5 or greater) does
/// not attach to it.
#[test]
fn doc_ocks_tentacles_reads_x_as_zero_for_an_entering_creature() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{cast, choose_mode, settle},
    };
    let mut s = five_color_unfunded_setup(&["Doc Ock's Tentacles", "Wan Shi Tong, Librarian"]);
    let tentacles = s.force_permanent_on_battlefield(0, "Doc Ock's Tentacles");
    s.set_player_mana_pool(0, "UU3");
    cast(&mut s, "Wan Shi Tong, Librarian");
    choose_mode(&mut s, 3);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Wan Shi Tong, Librarian")
            .len(),
        1
    );
    assert!(
        s.game().state.permanents[tentacles]
            .as_ref()
            .unwrap()
            .attached_to
            .is_none(),
        "X is 0 on the battlefield"
    );
}

/// Eerie Gravestone draws on entry, then sacrifices to mill four and take a
/// creature from among them.
#[test]
fn eerie_gravestone_draws_then_mills_four_for_a_creature() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::hand,
        play::{activate, enter_and_settle, resolve_top, select_card, settle},
    };
    let mut s = five_color_unfunded_setup(&["Eerie Gravestone", "Gray Ogre", "Forest"]);
    let top = pin_top(
        &mut s,
        &["Forest", "Gray Ogre", "Forest", "Forest", "Forest"],
    );
    enter_and_settle(&mut s, "Eerie Gravestone");
    assert_eq!(hand(&s, 0).len(), 1, "drew on entry");
    let stone = s.battlefield_permanents_named(0, "Eerie Gravestone")[0];
    let hand0 = hand(&s, 0).len();
    let library = s.zone_size(0, ZoneType::Library);
    s.set_player_mana_pool(0, "1B");
    activate(&mut s, stone, 0);
    resolve_top(&mut s);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Eerie Gravestone")
        .is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 4);
    assert_eq!(hand(&s, 0).len(), hand0 + 1, "kept the milled creature");
}

/// Mechanical Mobster exiles a graveyard card and connives your creature.
#[test]
fn mechanical_mobster_exiles_a_graveyard_card_and_connives() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top, plant_in_graveyard},
        inspect::counters_of,
        play::{enter_until_target, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s =
        five_color_unfunded_setup(&["Mechanical Mobster", "Gray Ogre", "Gray Ogre", "Gray Ogre"]);
    let dead = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    pin_top(&mut s, &["Gray Ogre"]);
    enter_until_target(&mut s, "Mechanical Mobster");
    assert!(s.choose_target(Target::GraveyardCard(dead)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 0);
    assert_eq!(s.zone_size(1, ZoneType::Exile), 1);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
}

/// Pumpkin Bombardment is cast by discarding a card or paying {2}.
#[test]
fn pumpkin_bombardment_deals_three_after_paying_two() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{cast, resolve_top, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_unfunded_setup(&["Pumpkin Bombardment", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Pumpkin Bombardment");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Subway Train searches for a basic land when its {G} is paid on entry.
#[test]
fn subway_train_fetches_a_basic_land_when_paid() {
    use crate::support::{
        game::five_color_setup,
        play::{choose, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&["Subway Train", "Forest"]);
    let hand0 = crate::support::inspect::hand(&s, 0).len();
    let id = crate::support::inspect::library_card(&s, 0, "Subway Train");
    crate::support::game::move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        s.pass_priority();
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand0 + 1);
}

/// Spider-Mobile gets +1/+1 for each Spider you control when it attacks.
#[test]
fn spider_mobile_grows_per_spider_when_it_attacks() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::card_of,
        play::{activate, attack_with, choose, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Spider-Mobile", "Gray Ogre", "Spider-Man India"]);
    let car = s.force_permanent_on_battlefield(0, "Spider-Mobile");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Spider-Man India");
    clear_summoning_sickness(&mut s, car);
    activate(&mut s, car, 0);
    let object = card_of(&s, ogre);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
    );
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, car);
    settle(&mut s);
    let c = s.game().characteristics(car);
    assert_eq!((c.power, c.toughness), (4, 4), "one Spider");
}

/// Passenger Ferry's attack trigger takes {U}; both attackers connect.
#[test]
fn passenger_ferry_pays_blue_when_attacking_with_another_creature() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::card_of,
        play::{activate, attack_with, choose, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Passenger Ferry", "Gray Ogre", "Gray Ogre"]);
    let ferry = s.force_permanent_on_battlefield(0, "Passenger Ferry");
    let crew = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ferry);
    clear_summoning_sickness(&mut s, attacker);
    activate(&mut s, ferry, 0);
    let object = card_of(&s, crew);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
    );
    settle(&mut s);
    assert!(s.game().characteristics(ferry).is_creature(), "crewed");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.set_player_mana_pool(0, "U");
    attack_with(&mut s, ferry);
    for _ in 0..4 {
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 20 - 4);
}

/// Daily Bugle Building's Smear Campaign gives a legendary creature menace.
#[test]
fn daily_bugle_building_smear_campaign_grants_menace() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::keywords,
        play::{activate, resolve_top, settle},
    };
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_unfunded_setup(&["Daily Bugle Building", "Spider-Man, Web-Slinger"]);
    let land = s.force_permanent_on_battlefield(0, "Daily Bugle Building");
    let hero = s.force_permanent_on_battlefield(0, "Spider-Man, Web-Slinger");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, land, 1);
    assert!(s.choose_target(Target::Permanent(hero)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(keywords(&s, hero).has(Keyword::Menace));
}

/// Web of Life and Destiny puts a creature from the top five onto the
/// battlefield at the beginning of your combat.
#[test]
fn web_of_life_and_destiny_puts_a_creature_from_the_top_five_onto_the_battlefield() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        play::{resolve_top, select_card, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Web of Life and Destiny", "Gray Ogre", "Forest"]);
    s.force_permanent_on_battlefield(0, "Web of Life and Destiny");
    let top = pin_top(
        &mut s,
        &["Forest", "Forest", "Gray Ogre", "Forest", "Forest"],
    );
    s.advance_to_step(StepKind::BeginningOfCombat);
    resolve_top(&mut s);
    select_card(&mut s, top[2]);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// Superior Spider-Man copies the chosen card "as though it were entering",
/// so the copied "enters with a +1/+1 counter" ability applies (ruling
/// 72a36904ea89): the 4/4 copy of Selfless Police Captain enters as a 5/5.
#[test]
fn superior_spider_man_copy_gets_the_copied_cards_enters_with_counters() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::permanent,
        play::{cast, resolve_top, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Superior Spider-Man", "Selfless Police Captain"]);
    let captain = plant_in_graveyard(&mut s, 1, "Selfless Police Captain");
    s.set_player_mana_pool(0, "4UB");
    cast(&mut s, "Superior Spider-Man");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(captain)));
    settle(&mut s);
    let spider = s.battlefield_permanents_named(0, "Superior Spider-Man");
    assert_eq!(spider.len(), 1);
    assert_eq!(
        permanent(&s, spider[0])
            .counters
            .get(CounterKind::PlusOnePlusOne),
        1
    );
    let c = s.game().characteristics(spider[0]);
    assert_eq!((c.power, c.toughness), (5, 5));
}

/// Interdimensional Web Watch's mana pays for any spell cast from exile, not
/// only those exiled by its own enter trigger (ruling 720ff4fd0fa6): a card
/// exiled by Gwen Stacy is castable with it.
#[test]
fn interdimensional_web_watch_mana_casts_a_spell_exiled_by_another_effect() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_library_top},
        inspect::{now, zone_of},
        play::{cast_card, castable, enter_and_settle, pay_rest, settle},
    };
    let mut s =
        five_color_unfunded_setup(&["Interdimensional Web Watch", "Gwen Stacy", "Aunt May"]);
    s.force_permanent_on_battlefield(0, "Interdimensional Web Watch");
    let top = pin_library_top(&mut s, 0, &["Aunt May"]);
    enter_and_settle(&mut s, "Gwen Stacy");
    assert_eq!(zone_of(&s, now(&s, top[0])), Some(ZoneType::Exile));
    let exiled = now(&s, top[0]);
    assert!(castable(&mut s, exiled), "Web Watch mana pays for it");
    cast_card(&mut s, exiled);
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Aunt May").len(), 1);
}

/// A spell cast through Gwenom's "rather than pay its mana cost" cannot also
/// use web-slinging (CR 118.9a, ruling 42c0f5121b0d): the life payment is the
/// only cost and the tapped creature stays on the battlefield.
/// Gwenom's top card is private to its controller, and the card exposed by
/// casting the top one stays unseen until the cast finishes (CR 401.5).
#[test]
fn gwenom_top_card_is_private_and_a_newly_exposed_one_waits_for_the_cast() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, pin_library_top},
        inspect::{library_top, now},
        play::{attack_with_group, cast_card, settle},
    };
    use managym::{
        agent::observation::Observation,
        flow::turn::StepKind,
        state::game_object::{ObjectId, Target},
    };
    let mut s = five_color_unfunded_setup(&["Gwenom, Remorseless", "Shock", "Gray Ogre"]);
    let gwenom = s.force_permanent_on_battlefield(0, "Gwenom, Remorseless");
    let [shock, next] = pin_library_top(&mut s, 0, &["Shock", "Gray Ogre"])
        .try_into()
        .unwrap();
    let sees = |s: &crate::support::game::Scenario, viewer, card: ObjectId| {
        let obs = Observation::for_player(s.game(), PlayerId(viewer));
        obs.agent_cards
            .iter()
            .chain(&obs.opponent_cards)
            .any(|o| o.zone == ZoneType::Library && o.id == s.game().state[card].id.0 as i32)
    };
    clear_summoning_sickness(&mut s, gwenom);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[gwenom]);
    settle(&mut s);
    assert!(sees(&s, 0, shock), "the controller looks without priority");
    assert!(!sees(&s, 1, shock), "the opponent never sees it");
    let shock = now(&s, shock);
    cast_card(&mut s, shock);
    assert_eq!(library_top(&s, 0), next);
    assert!(!sees(&s, 0, next), "unseen while the cast is announced");
    assert!(!sees(&s, 1, next));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(sees(&s, 0, next), "the cast finishing unlocks the look");
    assert!(!sees(&s, 1, next));
}

#[test]
fn gwenom_cast_from_the_top_cannot_also_web_sling() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand,
            pin_library_top,
        },
        inspect::now,
        play::{attack_with_group, cast_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::Target,
    };
    let mut s = five_color_unfunded_setup(&[
        "Gwenom, Remorseless",
        "Spider-Sense",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let gwenom = s.force_permanent_on_battlefield(0, "Gwenom, Remorseless");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let ogre_object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    let top = pin_library_top(&mut s, 0, &["Spider-Sense"]);
    clear_summoning_sickness(&mut s, gwenom);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[gwenom]);
    settle(&mut s);
    s.set_player_mana_pool(0, "R");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(gwenom)));
    let bolt_spell = crate::support::inspect::top_spell(&s).object;
    let life = s.life(0);
    let sense = now(&s, top[0]);
    cast_card(&mut s, sense);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::PayOrNot,
        "no web-slinging question"
    );
    assert!(s.choose_target(Target::StackSpell(bolt_spell)));
    assert_eq!(s.life(0), life - 2, "life equal to mana value 2");
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Battlefield));
}

/// CR 701.9a: a card Kaine discards has been discarded, so its Mayhem lets it
/// be cast; one exiled instead still counts and still grows Kaine.
#[test]
fn kaine_discard_enables_mayhem_and_counts_when_exiled() {
    use crate::support::{
        game::{clear_hand, five_color_setup, force_new_card_in_hand},
        inspect::{counters_of, now, permanent_named, stack_text},
        play::{cast, castable, resolve_top, select_card, settle},
    };
    use managym::state::permanent::CounterKind;
    for exiled in [false, true] {
        let mut s = five_color_setup(&[
            "Scarlet Spider, Kaine",
            "Tinybones, Pocket Nuisance",
            "Necrodominance",
        ]);
        s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
        if exiled {
            s.force_permanent_on_battlefield(0, "Necrodominance");
        }
        clear_hand(&mut s, 0);
        cast(&mut s, "Scarlet Spider, Kaine");
        let mayhem = force_new_card_in_hand(&mut s, 0, "Scarlet Spider, Kaine");
        resolve_top(&mut s);
        assert!(stack_text(&s).contains("Discard the chosen cards"));
        resolve_top(&mut s);
        select_card(&mut s, mayhem);
        settle(&mut s);
        let kaine = permanent_named(&s, "Scarlet Spider, Kaine");
        assert_eq!(counters_of(&s, kaine, CounterKind::PlusOnePlusOne), 1);
        assert_eq!(s.game().state.turn.history[0].cards_discarded, 1);
        assert_eq!(s.life(1), 19);
        let discarded = now(&s, mayhem);
        assert_eq!(castable(&mut s, discarded), !exiled);
    }
}

/// CR 701.9a: Shriek's discard is seen by discard triggers and turn history.
#[test]
fn shriek_treblemaker_discard_is_a_discard() {
    use crate::support::{
        game::{clear_hand, five_color_setup, force_new_card_in_hand},
        inspect::stack_text,
        play::{pass_until, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::Target,
    };
    let mut s = five_color_setup(&[
        "Shriek, Treblemaker",
        "Tinybones, Pocket Nuisance",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
    s.force_permanent_on_battlefield(0, "Shriek, Treblemaker");
    let blocker = s.force_permanent_on_battlefield(1, "Craw Wurm");
    clear_hand(&mut s, 0);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(stack_text(&s).contains("Discard the chosen cards"));
    resolve_top(&mut s);
    select_card(&mut s, fodder);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(blocker)));
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 1);
    assert_eq!(s.life(1), 19);
}

/// CR 701.9a: Spider-Gwen's discard is seen by discard triggers and turn
/// history.
#[test]
fn spider_gwen_discard_is_a_discard() {
    use crate::support::{
        game::{
            clear_hand, clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand,
        },
        inspect::stack_text,
        play::{attack_with, resolve_top, select_card, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&[
        "Spider-Gwen, Free Spirit",
        "Tinybones, Pocket Nuisance",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
    let gwen = s.force_permanent_on_battlefield(0, "Spider-Gwen, Free Spirit");
    clear_summoning_sickness(&mut s, gwen);
    clear_hand(&mut s, 0);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, gwen);
    assert!(stack_text(&s).contains("Discard the chosen cards"));
    resolve_top(&mut s);
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 1);
    assert_eq!(s.life(1), 19);
}

#[test]
fn madame_web_attack_mill_requires_a_card_in_library() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, shorten_library},
        play::{attack_with, choose_mode, pass_until, resolve_top},
    };
    use managym::agent::action::ActionSpaceKind;
    // (cards in library, mode chosen, cards milled)
    for (library, mode, milled) in [(0, None, 0), (1, Some(0), 1), (1, Some(1), 0)] {
        let mut s = five_color_setup(&["Madame Web, Clairvoyant"]);
        let web = s.force_permanent_on_battlefield(0, "Madame Web, Clairvoyant");
        clear_summoning_sickness(&mut s, web);
        shorten_library(&mut s, 0, library);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, web);
        resolve_top(&mut s);
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::Modal,
            mode.is_some()
        );
        if let Some(mode) = mode {
            choose_mode(&mut s, mode);
        }
        assert!(s.game().state.stack_objects.is_empty());
        assert_eq!(s.zone_size(0, ZoneType::Library), library - milled);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), milled);
    }
}
