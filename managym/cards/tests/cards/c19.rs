//! Tests for cards filed in `src/c19.rs`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, force_lands,
        move_from_library, move_to_hand, player_effect, until_end_of_turn, Scenario,
    },
    inspect::{card_of, counters_of, top_spell, zone_of},
    play::{
        activate, activate_card, attack_with, cast, cast_card, cast_only, castable, pay_rest,
        resolve_top, select_card, settle,
    },
};

use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        observation::Observation,
    },
    flow::turn::StepKind,
    state::{
        ability::{Effect, EffectValue, PaymentCost},
        card::{ActivatedAbilityDefinition, SacrificeCost},
        effect::{EffectDuration, Modification},
        game_object::{PlayerId, Target},
        mana::{Color, Mana, ManaCost},
        permanent::CounterKind,
        player::ManaPayment,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

#[test]
fn dockside_extortionist_makes_a_treasure_per_opponent_artifact_and_enchantment() {
    let mut s = five_color_setup(&[
        "Dockside Extortionist",
        "Meteorite",
        "Beastmaster Ascension",
    ]);
    s.force_permanent_on_battlefield(1, "Meteorite");
    s.force_permanent_on_battlefield(1, "Meteorite");
    s.force_permanent_on_battlefield(1, "Beastmaster Ascension");
    let dual_type = s.force_permanent_on_battlefield(1, "Meteorite");
    crate::support::game::until_end_of_turn(
        &mut s,
        dual_type,
        managym::state::effect::Modification::AddTypes(vec![
            managym::state::card::CardType::Enchantment,
        ]),
    );
    // Your own artifacts do not count.
    s.force_permanent_on_battlefield(0, "Meteorite");
    cast(&mut s, "Dockside Extortionist");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 4);
    assert!(s
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());
}

const K_RRIK: &str = "K'rrik, Son of Yawgmoth";

fn choose_life(s: &mut Scenario, symbol: &str) {
    let label = format!("Pay 2 life for {symbol}");
    let actions = Observation::for_player(s.game(), PlayerId(0))
        .action_space
        .actions;
    let index = actions
        .iter()
        .position(|action| action.description.as_deref() == Some(&label))
        .unwrap_or_else(|| panic!("missing {label} in {actions:?}"));
    s.step_action(index);
}

#[test]
fn krrik_cast_keeps_black_and_mana_value_seven_for_every_payment_mix() {
    let mut root = five_color_unfunded_setup(&[K_RRIK]);
    root.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut root, 0, "Plains", 4);
    force_lands(&mut root, 0, "Swamp", 3);
    for pips in 0..=3 {
        let mut s = root.clone();
        let object = cast(&mut s, K_RRIK);
        assert!(s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. })));
        for _ in 0..pips {
            choose_life(&mut s, "{B/P}");
        }
        pay_rest(&mut s);
        let spell = top_spell(&s);
        assert_eq!(s.life(0), 20 - 2 * pips);
        assert_eq!(spell.spent.life(), 2 * pips as u32);
        assert_eq!(spell.spent.mana().len(), (7 - pips) as usize);
        assert_eq!(
            s.game().state[object]
                .mana_cost
                .as_ref()
                .unwrap()
                .mana_value,
            7
        );
        assert_eq!(s.game().state[object].colors(), [Color::Black].into());
    }
}

#[test]
fn krrik_cast_obeys_life_floor_and_locked_life() {
    let mut root = five_color_unfunded_setup(&[K_RRIK]);
    let card = move_to_hand(&mut root, K_RRIK);
    root.set_player_mana_pool(0, "4BB");
    let mut locked = root.clone();
    player_effect(
        &mut locked,
        0,
        Modification::LifeTotalCantChange,
        EffectDuration::Indefinite,
    );
    assert!(!castable(&mut locked, card));
    root.game_mut().scenario_set_life(PlayerId(0), 1);
    assert!(!castable(&mut root, card));
    root.game_mut().scenario_set_life(PlayerId(0), 2);
    assert!(castable(&mut root, card));
    cast_card(&mut root, card);
    pay_rest(&mut root);
    assert_eq!(root.life(0), 0);
    assert!(root.game().is_game_over());
}

#[test]
fn krrik_substitutes_life_for_black_spell_pips() {
    let name = "K'rrik, Son of Yawgmoth";
    let mut root = five_color_unfunded_setup(&[name, "Reassembling Skeleton"]);
    let krrik = root.force_permanent_on_battlefield(0, name);
    let spell = move_to_hand(&mut root, "Reassembling Skeleton");
    for (cost, symbol) in [("{B}", "{B}"), ("{B/R}", "{B/R}"), ("{2/B}", "{B}")] {
        let mut s = root.clone();
        s.game_mut().state[spell].mana_cost = Some(ManaCost::parse(cost));
        assert!(castable(&mut s, spell), "{cost}");
        cast_card(&mut s, spell);
        choose_life(&mut s, symbol);
        assert_eq!(s.life(0), 18);
        assert_eq!(top_spell(&s).spent.life(), 2);
        assert!(top_spell(&s).spent.mana().is_empty());
    }

    let mut generic = root.clone();
    generic.game_mut().state[spell].mana_cost = Some(ManaCost::parse("{1}"));
    assert!(!castable(&mut generic, spell));
    until_end_of_turn(&mut root, krrik, Modification::LoseAllAbilities);
    root.game_mut().state[spell].mana_cost = Some(ManaCost::parse("{B}"));
    assert!(!castable(&mut root, spell));
    root.force_permanent_on_battlefield(1, name);
    assert!(!castable(&mut root, spell));
}

#[test]
fn krrik_keeps_life_payments_when_mana_can_be_spent_as_any_type() {
    let mut s =
        five_color_unfunded_setup(&[K_RRIK, "Vizier of the Menagerie", "Reassembling Skeleton"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    force_lands(&mut s, 0, "Plains", 4);
    cast(&mut s, K_RRIK);
    pay_rest(&mut s);
    assert_eq!(s.life(0), 14);
    settle(&mut s);

    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Reassembling Skeleton");
    choose_life(&mut s, "{P}");
    pay_rest(&mut s);
    assert_eq!(s.life(0), 12);
    assert_eq!(top_spell(&s).spent.life(), 2);
}

#[test]
fn krrik_pays_black_activation_fees() {
    let mut s = five_color_unfunded_setup(&[K_RRIK, "Reassembling Skeleton", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, K_RRIK);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, source);
    s.game_mut().state[object].activated_abilities = vec![
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{B}"),
            effects: vec![Effect::add_mana(Mana::parse("R"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{B}"),
            effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            ..Default::default()
        },
    ];
    s.allow_priority_floats();
    activate(&mut s, source, 0);
    choose_life(&mut s, "{B}");
    assert_eq!(s.life(0), 18);

    activate(&mut s, source, 1);
    choose_life(&mut s, "{B}");
    settle(&mut s);
    assert_eq!(s.life(0), 16);

    s.set_player_mana_pool(0, "1");
    let skeleton = move_from_library(&mut s, 0, "Reassembling Skeleton", ZoneType::Graveyard);
    activate_card(&mut s, skeleton, 0);
    choose_life(&mut s, "{B}");
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), 14);
    assert_eq!(
        s.battlefield_permanents_named(0, "Reassembling Skeleton")
            .len(),
        1
    );
}

#[test]
fn krrik_cannot_be_sacrificed_to_fund_a_selected_life_substitution() {
    let mut s =
        five_color_unfunded_setup(&[K_RRIK, "Gray Ogre", "Sol Ring", "Reassembling Skeleton"]);
    let krrik = s.force_permanent_on_battlefield(0, K_RRIK);
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let altar = s.force_permanent_on_battlefield(0, "Sol Ring");
    let object = card_of(&s, altar);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::Sacrifice(SacrificeCost {
            count: 1,
            predicate: CardPredicate::creature(),
            another: false,
            attached_to_source: false,
        })],
        effects: vec![Effect::add_mana(Mana::parse("2"))],
        ..Default::default()
    }];
    force_lands(&mut s, 0, "Swamp", 1);
    cast(&mut s, "Reassembling Skeleton");
    let mut mana = s.clone();
    activate(&mut mana, altar, 0);
    select_card(&mut mana, card_of(&s, krrik));
    pay_rest(&mut mana);
    assert_eq!(mana.life(0), 20);
    assert!(mana.game().state.permanents[krrik].is_none());

    choose_life(&mut s, "{B}");
    assert_eq!(s.life(0), 20);
    activate(&mut s, altar, 0);
    if s.action_space().kind != ActionSpaceKind::PayOrNot {
        select_card(&mut s, card_of(&mana, other));
    }
    pay_rest(&mut s);
    assert_eq!(s.life(0), 18);
    assert!(s.game().state.permanents[krrik].is_some());
    assert!(s.game().state.permanents[other].is_none());
}

#[test]
fn krrik_can_pay_life_and_be_sacrificed_for_the_same_spell() {
    let mut s = five_color_unfunded_setup(&[K_RRIK, "Eaten Alive", "Gray Ogre"]);
    let krrik = s.force_permanent_on_battlefield(0, K_RRIK);
    let sacrificed = card_of(&s, krrik);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Eaten Alive");
    assert!(s.choose_target(Target::Permanent(target)));
    if s.game().pending_choice.is_some() {
        select_card(&mut s, sacrificed);
    }
    if s.game().pending_choice.is_some() {
        choose_life(&mut s, "{B}");
    }
    assert_eq!(top_spell(&s).spent.life(), 2);
    assert_eq!(s.life(0), 18);
    assert_eq!(zone_of(&s, sacrificed), Some(ZoneType::Graveyard));
}

#[test]
fn krrik_cast_trigger_resolves_even_if_the_spell_is_countered_and_lifelink_gains_life() {
    let mut s = five_color_unfunded_setup(&[K_RRIK, "Reassembling Skeleton", "Counterspell"]);
    let krrik = s.force_permanent_on_battlefield(0, K_RRIK);
    clear_summoning_sickness(&mut s, krrik);
    s.set_player_mana_pool(0, "1");
    s.set_player_mana_pool(1, "UU");
    let spell = cast(&mut s, "Reassembling Skeleton");
    choose_life(&mut s, "{B}");
    pay_rest(&mut s);
    let mut countered = s.clone();
    countered.force_card_in_hand(1, "Counterspell");
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, krrik, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(top_spell(&s).object, spell);

    countered.pass_priority();
    cast_only(&mut countered);
    assert!(countered.choose_target(Target::StackSpell(spell)));
    pay_rest(&mut countered);
    settle(&mut countered);
    assert_eq!(zone_of(&countered, spell), Some(ZoneType::Graveyard));
    assert_eq!(
        counters_of(&countered, krrik, CounterKind::PlusOnePlusOne),
        1
    );

    countered.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut countered, krrik);
    countered.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(countered.life(0), 21);
    assert_eq!(countered.life(1), 17);
}

#[test]
fn krrik_can_pay_black_mana_after_choosing_a_teamwork_tap() {
    let mut s = five_color_unfunded_setup(&[
        K_RRIK,
        "Cruel Alliance",
        "Hill Giant",
        "Ironheart, Clever Champion",
    ]);
    s.force_permanent_on_battlefield(0, K_RRIK);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let target = s.force_permanent_on_battlefield(1, "Ironheart, Clever Champion");
    s.set_player_mana_pool(0, "2");
    cast(&mut s, "Cruel Alliance");
    assert!(s.choose_target(Target::Permanent(target)));
    let tapped = card_of(&s, giant);
    select_card(&mut s, tapped);
    crate::support::play::choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose_life(&mut s, "{B}");
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.life(), 2);
    settle(&mut s);
    assert!(s.game().state.permanents[target].is_none());
}

#[test]
fn krrik_can_pay_black_mana_to_turn_a_manifest_face_up() {
    let name = "Cecil, Dark Knight";
    let mut s = five_color_unfunded_setup(&[K_RRIK, name]);
    s.force_permanent_on_battlefield(0, K_RRIK);
    let card = crate::support::inspect::library_card(&s, 0, name);
    let object = s.game_mut().manifest(card, PlayerId(0));
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::choose(
        &mut s,
        |a| matches!(a, Action::TurnFaceUp { object: chosen, .. } if *chosen == object),
    );
    choose_life(&mut s, "{B}");
    assert_eq!(s.life(0), 18);
    assert!(!s.game().state[object].is_face_down());
}

/// Bone Miser reacts to each discarded card type; discarding as a cost
/// resolves its trigger before the spell.
#[test]
fn bone_miser_rewards_discarded_creature_land_and_other_cards() {
    use crate::support::{
        game::{clear_hand, force_new_card_in_hand},
        play::cast_card,
    };
    for (discard, zombies, hand_size) in
        [("Gray Ogre", 1, 0), ("Mountain", 0, 0), ("Sol Ring", 0, 1)]
    {
        let mut s = five_color_unfunded_setup(&["Bone Miser", "Thrill of Possibility", discard]);
        force_lands(&mut s, 0, "Mountain", 2);
        s.force_permanent_on_battlefield(0, "Bone Miser");
        clear_hand(&mut s, 0);
        let spell = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
        let fodder = force_new_card_in_hand(&mut s, 0, discard);
        cast_card(&mut s, spell);
        select_card(&mut s, fodder);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Zombie Token").len(),
            zombies,
            "{discard}"
        );
        // Thrill draws two; a non-creature, non-land discard draws one more.
        assert_eq!(s.zone_size(0, ZoneType::Hand), 2 + hand_size, "{discard}");
        // CR 106.4: the {B}{B} from a discarded land waits in the pool.
        let black = s.game().state.players[0].mana_pool.total();
        assert_eq!(
            black,
            if discard == "Mountain" { 2 } else { 0 },
            "{discard}"
        );
    }
}

/// 2025-02-07: Bone Miser's abilities are triggered abilities, so a land
/// discarded as a cost puts the {B}{B} trigger on the stack above the spell
/// (not a mana ability); it resolves first, and Bone Miser has no activated
/// abilities to offer.
#[test]
fn bone_miser_discard_cost_triggers_above_the_spell_and_is_not_a_mana_ability() {
    use crate::support::{
        game::{clear_hand, force_new_card_in_hand},
        play::cast_card,
    };
    use managym::state::stack_object::StackObject;
    let mut s = five_color_unfunded_setup(&["Bone Miser", "Thrill of Possibility", "Mountain"]);
    force_lands(&mut s, 0, "Mountain", 2);
    s.force_permanent_on_battlefield(0, "Bone Miser");
    clear_hand(&mut s, 0);
    let spell = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
    let fodder = force_new_card_in_hand(&mut s, 0, "Mountain");
    cast_card(&mut s, spell);
    select_card(&mut s, fodder);
    let stack = &s.game().state.stack_objects;
    assert!(
        matches!(
            stack.as_slice(),
            [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
        ),
        "the trigger waits above the spell: {stack:?}"
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
}
