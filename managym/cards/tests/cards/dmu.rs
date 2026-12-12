//! Tests for cards filed in `src/dmu.rs`, in card order.
use crate::support::game::five_color_setup;
use managym::agent::action::Action;
use managym::agent::action::ActionSpaceKind;
use managym::state::game_object::PlayerId;

/// Tolarian Terror costs {1} less for each instant and sorcery card in its
/// caster's graveyard, and no less for a creature card there.
#[test]
fn tolarian_terror_costs_less_per_instant_and_sorcery_in_the_graveyard() {
    use crate::support::game::plant_in_graveyard;
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands, force_new_card_in_hand},
        inspect::top_spell,
        play::{cast_card, castable},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&[
        "Tolarian Terror",
        "Lightning Strike",
        "Consider",
        "Gray Ogre",
    ]);
    force_lands(&mut s, 0, "Island", 5);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let terror = force_new_card_in_hand(&mut s, 0, "Tolarian Terror");
    plant_in_graveyard(&mut s, 0, "Lightning Strike");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    assert!(!castable(&mut s, terror), "one instant: {{5}}{{U}}");
    plant_in_graveyard(&mut s, 0, "Consider");
    assert!(castable(&mut s, terror), "two spells: {{4}}{{U}}");
    cast_card(&mut s, terror);
    assert_eq!(top_spell(&s).spent.total(), 5);
}

#[test]
fn tolarian_terror_reduces_the_adjusted_cost_to_no_less_than_blue() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, plant_in_graveyard},
        inspect::top_spell,
        play::{cast_card, castable},
    };
    use managym::state::{
        ability::Condition, card::AlternativeCost, mana::ManaCost, player::ManaPayment,
    };
    let mut s = five_color_unfunded_setup(&[
        "Tolarian Terror",
        "Consider",
        "Lightning Strike",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    for _ in 0..4 {
        plant_in_graveyard(&mut s, 0, "Consider");
        plant_in_graveyard(&mut s, 0, "Lightning Strike");
    }
    let terror = force_new_card_in_hand(&mut s, 0, "Tolarian Terror");
    s.set_player_mana_pool(0, "8");
    assert!(!castable(&mut s, terror));
    let mut printed = s.clone();
    printed.set_player_mana_pool(0, "U");
    cast_card(&mut printed, terror);
    assert_eq!(top_spell(&printed).spent.total(), 1);

    use managym::state::{
        cost_modification::{CostModification, CostSubject},
        predicate::CardPredicate,
    };
    let taxer = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let taxer = crate::support::inspect::card_of(&s, taxer);
    s.game_mut().state[taxer]
        .statics
        .push(CostModification::increase(CostSubject::spells(CardPredicate::creature()), 8).into());
    s.game_mut().state[terror]
        .alternative_costs
        .push(AlternativeCost::pay_mana(
            ManaCost::parse("{1}{U}"),
            Condition::YourTurn,
        ));
    s.set_player_mana_pool(0, "1U");
    cast_card(&mut s, terror);
    assert_eq!(top_spell(&s).spent.total(), 2);
    assert_eq!(s.game().state[top_spell(&s).object].mana_value_with_x(0), 7);
}

/// Ward {2}: an opponent's spell aimed at Tolarian Terror is countered unless
/// that player pays {2}.
#[test]
fn tolarian_terror_ward_counters_a_spell_unless_two_is_paid() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, force_lands},
        inspect::permanent,
        play::cast_only,
    };
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        flow::turn::StepKind,
        state::game_object::PlayerId,
    };
    for pay in [false, true] {
        let mut s = five_color_unfunded_setup(&["Tolarian Terror", "Lightning Strike"]);
        let terror = s.force_permanent_on_battlefield(0, "Tolarian Terror");
        force_lands(&mut s, 1, "Mountain", 4);
        clear_hand(&mut s, 0);
        clear_hand(&mut s, 1);
        s.force_card_in_hand(1, "Lightning Strike");
        s.advance_to_active_step(1, StepKind::Main);
        cast_only(&mut s);
        s.choose_target_named("Tolarian Terror");
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert!(s.take_action_by_type(if pay {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        s.pass_priority();
        s.pass_priority();
        assert_eq!(permanent(&s, terror).damage, if pay { 3 } else { 0 });
    }
}

/// Garna asks whether the other creature was attacking as it last existed
/// (CR 603.10a): an attacker that dies in combat draws a card; a creature
/// that dies outside combat, or beside Garna in one event, deals 1 damage to
/// each opponent. Both seats see the departed creature's attacking status on
/// the stacked trigger, and the acting seat's text says so.
#[test]
fn garna_draws_for_a_dying_attacker_and_pings_otherwise() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::hand,
        play::{attack_with, bolt, cast, pass_until, settle},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
        },
        state::{game_object::PlayerId, player::ManaPayment},
    };
    let stacked = |s: &crate::support::game::Scenario| {
        [PlayerId(0), PlayerId(1)].map(|viewer| {
            Observation::for_player(s.game(), viewer)
                .continuation
                .into_iter()
                .find(|frame| frame.kind == 3)
                .expect("Garna's trigger")
                .effect_execution
        })
    };
    // An attacker blocked and killed in combat.
    let mut s = five_color_setup(&[
        "Garna, Bloodfist of Keld",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Garna, Bloodfist of Keld");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    let block = s
        .action_space()
        .actions
        .iter()
        .position(|a| {
            matches!(a, Action::DeclareBlocker { blocker, attacker: Some(at), .. }
                if *blocker == giant && *at == ogre)
        })
        .unwrap();
    s.step_action(block);
    s.advance_until(
        |s| !s.game().state.stack_objects.is_empty(),
        "Garna's trigger".into(),
    );
    let attacking = stacked(&s);
    assert!(attacking.iter().all(|tokens| !tokens.is_empty()));
    assert_eq!(attacking[0], attacking[1], "public last known information");
    let text = s
        .game()
        .decision_context(PlayerId(0))
        .unwrap()
        .pending
        .join(" ");
    assert!(text.contains("attacking"), "{text}");
    let before = hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    s.assert_life(1, 20);

    // A creature that was not attacking.
    let mut s = five_color_setup(&["Garna, Bloodfist of Keld", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Garna, Bloodfist of Keld");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    bolt(&mut s, ogre);
    let resting = stacked(&s);
    assert_ne!(resting[0], attacking[0]);
    let text = s
        .game()
        .decision_context(PlayerId(0))
        .unwrap()
        .pending
        .join(" ");
    assert!(!text.contains("attacking"), "{text}");
    let before = hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before);
    s.assert_life(1, 19);

    // Garna dying beside another creature still sees it die (CR 603.10a),
    // and does not trigger for itself.
    let mut s = five_color_setup(&["Garna, Bloodfist of Keld", "Gray Ogre", "Fumigate"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Garna, Bloodfist of Keld");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Fumigate");
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "one Garna trigger".into(),
    );
    settle(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 22);
}

#[test]
fn bite_down_binds_both_targets_and_damages_loyalty() {
    use crate::support::game::five_color_setup;
    use crate::support::game::move_card;
    use crate::support::inspect::card_of;
    use crate::support::inspect::permanent_of;
    use crate::support::play::settle;
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::counters_of,
        play::cast_card,
    };
    use managym::state::zone::ZoneType;
    use managym::state::{
        card::{CardType, CardTypes},
        permanent::CounterKind,
        player::ManaPayment,
    };
    let mut s = five_color_setup(&["Bite Down", "Gray Ogre", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let walker = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = card_of(&s, walker);
    s.game_mut().state[card].types = CardTypes::new([CardType::Planeswalker]);
    set_counters(&mut s, walker, CounterKind::Loyalty, 5);
    let spell = force_new_card_in_hand(&mut s, 0, "Bite Down");
    cast_card(&mut s, spell);
    s.choose_target_named("Gray Ogre");
    s.choose_target_named("Hill Giant");
    let pending = s.game().clone();
    for blink in [None, Some(source), Some(walker)] {
        *s.game_mut() = pending.clone();
        set_counters(&mut s, source, CounterKind::PlusOnePlusOne, 1);
        let mut victim = walker;
        if let Some(id) = blink {
            let card = card_of(&s, id);
            let moved = move_card(&mut s, card, ZoneType::Exile);
            let returned = move_card(&mut s, moved, ZoneType::Battlefield);
            if id == walker {
                victim = permanent_of(&s, returned).unwrap();
                set_counters(&mut s, victim, CounterKind::Loyalty, 5);
            }
        }
        settle(&mut s);
        assert_eq!(
            counters_of(&s, victim, CounterKind::Loyalty),
            if blink.is_some() { 5 } else { 2 }
        );
    }
}

#[test]
fn token_producer_resolute_reinforcements() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Resolute Reinforcements"]);
    enter_and_settle(&mut s, "Resolute Reinforcements");
    crate::assert_creature_tokens(
        &s,
        "Soldier",
        1,
        (1, 1),
        &[managym::state::mana::Color::White],
        &[],
    );
}

#[test]
fn printed_creature_magnigoth_sentry() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Magnigoth Sentry", 4, 4, &[Keyword::Reach]);
}

#[test]
fn foundations_permanent_balmor_battlemage_captain() {
    use crate::support::game::five_color_setup;
    use crate::support::play::play_and_settle;
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Balmor, Battlemage Captain", "Gray Ogre", "Scout's Warning"]);
    let source = s.force_permanent_on_battlefield(0, "Balmor, Battlemage Captain");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    play_and_settle(&mut s, "Scout's Warning");
    assert_eq!(s.game().characteristics(source).pt(), (2, 3));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
    for id in [source, ogre] {
        assert!(s.game().characteristics(id).keywords.has(Keyword::Trample));
    }
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(!s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Trample));
}

#[test]
fn balmor_resolves_above_its_spell_and_locks_in_its_creatures() {
    use crate::support::{
        game::{animate, force_new_card_in_hand, response_priority_setup},
        inspect::{keywords, zone_of},
        play::{cast_card, resolve_top, settle},
    };
    use managym::state::{card::Keyword, zone::ZoneType};
    let mut s = response_priority_setup(&[
        "Balmor, Battlemage Captain",
        "Consider",
        "Counterspell",
        "Gray Ogre",
        "Sol Ring",
    ]);
    let balmor = s.force_permanent_on_battlefield(0, "Balmor, Battlemage Captain");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    s.set_player_mana_pool(0, "U");
    s.set_player_mana_pool(1, "UU");
    let spell = force_new_card_in_hand(&mut s, 0, "Consider");
    cast_card(&mut s, spell);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let mut uncountered = s.clone();
    resolve_top(&mut uncountered);
    assert!(keywords(&uncountered, balmor).has(Keyword::Trample));
    assert_eq!(zone_of(&uncountered, spell), Some(ZoneType::Stack));
    crate::counter_pending_spell(&mut s, spell, 1);
    settle(&mut s);
    assert_eq!(s.game().characteristics(balmor).pt(), (2, 3));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    animate(&mut s, ring);
    for id in [ogre, ring] {
        assert!(!keywords(&s, id).has(Keyword::Trample));
    }
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

#[test]
fn foundations_discard_pilfer() {
    crate::assert_revealed_discard("Pilfer", &["Gray Ogre", "Lightning Bolt", "Giant Growth"]);
}

#[test]
fn foundations_5d_micromancer() {
    crate::assert_optional_revealed_search(
        "Micromancer",
        &["Lightning Bolt", "Duress", "Primal Might"],
        &["Ghitu Lavarunner", "Day of Judgment"],
    );
}

/// With Doubling Season and Quina the controller orders the replacements; the
/// pending creation reads one Soldier token, in the singular.
#[test]
fn resolute_reinforcements_pending_token_is_counted_in_the_singular() {
    use crate::support::play::cast;

    let mut s = five_color_setup(&[
        "Resolute Reinforcements",
        "Doubling Season",
        "Quina, Qu Gourmet",
    ]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    cast(&mut s, "Resolute Reinforcements");
    let mut lines = Vec::new();
    for _ in 0..20 {
        let context = s.game().decision_context(PlayerId(0));
        lines.extend(
            context
                .into_iter()
                .flat_map(|context| context.pending)
                .filter(|line| line.starts_with("Pending: create")),
        );
        let settled = s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty();
        if !lines.is_empty() || settled {
            break;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    assert_eq!(lines, ["Pending: create 1 Soldier token."], "{lines:?}");
}

#[test]
fn prayer_of_binding_exiles_its_target_until_it_leaves_and_binds_both_appearances() {
    crate::support::cards::assert_linked_exile_departure("Prayer of Binding", true, 2);
}

#[test]
fn take_up_the_shield_adds_counter_lifelink_and_indestructible() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, pay_rest, resolve_top},
    };
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Take Up the Shield", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    eprintln!("PRE {}", s.game().state.stack_objects.len());
    resolve_top(&mut s);
    let chars = s.game().characteristics(ogre);
    assert_eq!(chars.pt(), (3, 3));
    assert!(chars.keywords.has(Keyword::Lifelink));
    assert!(chars.keywords.has(Keyword::Indestructible));
}

#[test]
fn take_up_the_shield_fizzles_when_its_only_target_is_gone() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::card_of,
        play::{cast, pay_rest, resolve_top},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Take Up the Shield", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    let object = card_of(&s, ogre);
    move_card(&mut s, object, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.game().state.stack_objects.is_empty());
}

/// The granted lifelink works: the creature's combat damage gains its
/// controller that much life (CR 702.15b).
#[test]
fn take_up_the_shield_lifelink_gains_life_from_combat_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, cast, pay_rest, resolve_top},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};
    let mut s = five_color_setup(&["Take Up the Shield", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    clear_summoning_sickness(&mut s, ogre);
    let lives = [s.life(0), s.life(1)];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.life(1), lives[1] - 3);
    assert_eq!(s.life(0), lives[0] + 3);
}

#[test]
fn plaza_of_heroes_reads_legends_and_restricts_its_any_color_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate, settle},
    };
    use managym::state::{game_object::Target, mana::Mana, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Plaza of Heroes",
        "Sram, Senior Edificer",
        "Gray Ogre",
        "Forest",
    ]);
    let plaza = s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let among = |s: &crate::support::game::Scenario| {
        s.game().characteristics(plaza).activated_abilities[2]
            .mana_choices()
            .unwrap()
    };
    assert_eq!(among(&s), [Mana::default()]);
    let sram = s.force_permanent_on_battlefield(0, "Sram, Senior Edificer");
    assert_eq!(among(&s), [Mana::parse("W")]);
    let restricted = s.game().characteristics(plaza).activated_abilities[1]
        .mana_choices()
        .unwrap();
    assert_eq!(restricted.len(), 5);
    let (class, _) = restricted[0].amounts_by_class().nth(1).unwrap();
    assert_eq!(
        class.unwrap().restriction.as_ref().unwrap().describe(),
        "legendary spells"
    );

    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    let card = card_of(&s, plaza);
    assert!(crate::support::play::offers_ability(&mut s, plaza, 3));
    activate(&mut s, plaza, 3);
    assert!(s.choose_target(Target::Permanent(sram)));
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let keywords = s.game().characteristics(sram).keywords;
    assert!(keywords.has(managym::state::card::Keyword::Hexproof));
    assert!(keywords.has(managym::state::card::Keyword::Indestructible));
}

/// Leaf-Crowned Visionary gives other Elves +1/+1 but not itself.
#[test]
fn leaf_crowned_visionary_pumps_other_elves_only() {
    use crate::support::game::five_color_setup;

    let mut s = five_color_setup(&["Leaf-Crowned Visionary", "Llanowar Elves"]);
    let visionary = s.force_permanent_on_battlefield(0, "Leaf-Crowned Visionary");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    assert_eq!(s.game().characteristics(visionary).pt(), (1, 1));
    assert_eq!(s.game().characteristics(elves).pt(), (2, 2));
}

/// The trigger resolves before the Elf spell and still draws for {G} when
/// the Visionary has left the battlefield in response.
#[test]
fn leaf_crowned_visionary_trigger_pays_after_it_left_the_battlefield() {
    use crate::support::{game::five_color_setup, inspect::card_of, play::cast};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Leaf-Crowned Visionary", "Llanowar Elves"]);
    let visionary = s.force_permanent_on_battlefield(0, "Leaf-Crowned Visionary");
    cast(&mut s, "Llanowar Elves");
    crate::support::play::pay_rest(&mut s);
    let object = card_of(&s, visionary);
    s.game_mut().move_object(object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    s.pass_priority();
    let hand = s.zone_size(0, ZoneType::Hand);
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::PayCost { .. })
    });
    crate::support::play::pay_rest(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the Elf spell is still pending"
    );
}

/// Casting a legendary spell from hand exiles until a legendary card of
/// lesser mana value, casts it free, and bottoms the other exiled cards;
/// legendary creatures get +X/+X for the legendary creatures controlled.
#[test]
fn jodah_casts_a_lesser_legendary_card_free_and_pumps_legends() {
    use crate::support::game::{five_color_setup, force_new_card_in_hand, pin_top};
    use crate::support::inspect::{now, offered_cards, zone_of};
    use crate::support::play::{cast_card, select_card, settle};
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Jodah, the Unifier",
        "Venser, Shaper Savant",
        "Tymna the Weaver",
        "Craw Wurm",
        "Gray Ogre",
    ]);
    let jodah = s.force_permanent_on_battlefield(0, "Jodah, the Unifier");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    let venser = force_new_card_in_hand(&mut s, 0, "Venser, Shaper Savant");
    let pinned = pin_top(&mut s, &["Craw Wurm", "Tymna the Weaver"]);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2UU");
    cast_card(&mut s, venser);
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    // Mana value 4 skips the nonlegendary Wurm and finds the mana value 3 Tymna.
    let offered = offered_cards(&s);
    assert_eq!(offered, vec![now(&s, pinned[1])]);
    select_card(&mut s, offered[0]);
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Library));
    // Tymna resolves before Venser, whose enter trigger then bounces the Ogre.
    for _ in 0..6 {
        if s.choose_target(Target::Permanent(ogre)) {
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
    // Jodah, Venser and Tymna: three legends, so 5/5 becomes 8/8.
    assert_eq!(s.game().characteristics(jodah).power, 8);
}

/// Jodah's exile-until finds a legendary card of lesser mana value; declining
/// the free cast leaves that card in exile (ruling 2022-09-09).
#[test]
fn jodah_declined_cast_leaves_the_legendary_card_in_exile() {
    use crate::support::game::{force_new_card_in_hand, pin_top};
    use crate::support::inspect::{now, offered_cards, zone_of};
    use crate::support::play::{cast_card, choose};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Jodah, the Unifier",
        "Venser, Shaper Savant",
        "Tymna the Weaver",
    ]);
    s.force_permanent_on_battlefield(0, "Jodah, the Unifier");
    let venser = force_new_card_in_hand(&mut s, 0, "Venser, Shaper Savant");
    let pinned = pin_top(&mut s, &["Tymna the Weaver"]);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2UU");
    cast_card(&mut s, venser);
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(offered_cards(&s), vec![now(&s, pinned[0])]);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Exile));
}

/// With no legendary nonland card of lesser mana value, the whole library is
/// exiled and then returns as the library (ruling 2022-09-09).
#[test]
fn jodah_with_no_legendary_card_exiles_then_restores_the_library() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::play::{cast_card, settle};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Jodah, the Unifier", "Venser, Shaper Savant", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, "Jodah, the Unifier");
    let venser = force_new_card_in_hand(&mut s, 0, "Venser, Shaper Savant");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2UU");
    let library = s.zone_size(0, ZoneType::Library);
    assert!(library > 0);
    cast_card(&mut s, venser);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 0, "exiled cards returned");
    assert_eq!(s.zone_size(0, ZoneType::Library), library);
}

/// The mana value of the spell that triggered Jodah comes only from its mana
/// cost: Ragavan dashed for {1}{R} is still mana value 1, so the mana value 1
/// Basri is not "lesser" and the library comes back untouched (ruling
/// 2022-09-09).
#[test]
fn jodah_trigger_uses_printed_mana_value_of_a_dashed_spell() {
    use crate::support::game::{force_new_card_in_hand, pin_top};
    use crate::support::inspect::{offered_cards, zone_of};
    use crate::support::play::{cast_card, choose, resolve_everything, spend_colorless};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Jodah, the Unifier",
        "Ragavan, Nimble Pilferer",
        "Basri, Tomorrow's Champion",
    ]);
    s.force_permanent_on_battlefield(0, "Jodah, the Unifier");
    let ragavan = force_new_card_in_hand(&mut s, 0, "Ragavan, Nimble Pilferer");
    let pinned = pin_top(&mut s, &["Basri, Tomorrow's Champion"]);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    cast_card(&mut s, ragavan);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(
        offered_cards(&s).is_empty(),
        "no legendary card of mana value 0"
    );
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Library));
    assert_eq!(s.zone_size(0, ZoneType::Exile), 0);
}
