//! Modern Horizons 3 card behavior.

use crate::support::{
    game::{five_color_setup, force_new_card_in_hand, move_card, player_effect, Scenario},
    inspect::{
        card_of, hand, library, offer_labels, offered_targets, permanent_named, stack_spell_card,
        zone_of,
    },
    play::{
        activate, bolt, cast, cast_card, choose_mode, resolve_top, settle, spend_colorless,
        target_opponent,
    },
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        observation::Observation,
    },
    flow::turn::StepKind,
    state::{
        effect::{EffectDuration, MaxHandSize, Modification},
        game_object::{ObjectId, PlayerId, Target},
        stack_object::StackObject,
        zone::ZoneType,
    },
};

fn necrodominance_setup(extra: &[&str]) -> Scenario {
    let names: Vec<&str> = ["Necrodominance"].iter().chain(extra).copied().collect();
    let mut s = five_color_setup(&names);
    s.force_permanent_on_battlefield(0, "Necrodominance");
    s
}

/// Reach the controller's end step and put the life payment in front of
/// them.
fn to_life_payment(s: &mut Scenario) {
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(s);
}

/// "Skip your draw step" (CR 614.10): the controller's turn passes from
/// upkeep to the main phase with no draw, while the opponent draws as
/// usual. Once Necrodominance leaves during upkeep, the draw step returns.
#[test]
fn necrodominance_skips_its_controllers_draw_step_while_on_the_battlefield() {
    let mut s = necrodominance_setup(&[]);
    s.advance_to_active_step(1, StepKind::Upkeep);
    let theirs = hand(&s, 1).len();
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(hand(&s, 1).len(), theirs + 1, "the opponent still draws");

    s.advance_to_active_step(0, StepKind::Upkeep);
    let (mine, deck) = (hand(&s, 0).len(), library(&s, 0).len());
    s.advance_until(
        |s| s.current_step() != StepKind::Upkeep,
        "upkeep ends".into(),
    );
    assert_eq!(s.current_step(), StepKind::Main, "no draw step");
    assert_eq!((hand(&s, 0).len(), library(&s, 0).len()), (mine, deck));

    s.advance_to_active_step(0, StepKind::Upkeep);
    let object = card_of(&s, permanent_named(&s, "Necrodominance"));
    move_card(&mut s, object, ZoneType::Exile);
    let mine = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(hand(&s, 0).len(), mine + 1, "the draw step returns");
}

/// "Your maximum hand size is five" sets the maximum in timestamp order
/// (CR 402.2, 613.11): an earlier "no maximum hand size" or reduction is
/// overwritten, a later one applies on top. Cleanup discards down to five,
/// and the discarded cards are exiled.
#[test]
fn necrodominance_sets_maximum_hand_size_five_in_timestamp_order() {
    let mut s = five_color_setup(&["Necrodominance", "Proft's Eidetic Memory"]);
    let mut earlier_memory = s.clone();
    earlier_memory.force_permanent_on_battlefield(0, "Proft's Eidetic Memory");
    earlier_memory.force_permanent_on_battlefield(0, "Necrodominance");
    assert_eq!(
        earlier_memory.game().maximum_hand_size(PlayerId(0)),
        Some(5)
    );

    s.force_permanent_on_battlefield(0, "Necrodominance");
    assert_eq!(s.game().maximum_hand_size(PlayerId(0)), Some(5));
    let mut later_memory = s.clone();
    later_memory.force_permanent_on_battlefield(0, "Proft's Eidetic Memory");
    assert_eq!(later_memory.game().maximum_hand_size(PlayerId(0)), None);

    for (change, later_maximum) in [
        (MaxHandSize::Adjust(-3), Some(2)),
        (MaxHandSize::Unlimited, None),
        (MaxHandSize::Set(8), Some(8)),
    ] {
        let change = Modification::MaxHandSize(change);
        let mut earlier = five_color_setup(&["Necrodominance"]);
        player_effect(&mut earlier, 0, change.clone(), EffectDuration::Indefinite);
        earlier.force_permanent_on_battlefield(0, "Necrodominance");

        let mut later = s.clone();
        player_effect(&mut later, 0, change, EffectDuration::Indefinite);
        for (scenario, expected) in [(earlier, Some(5)), (later, later_maximum)] {
            assert_eq!(scenario.game().maximum_hand_size(PlayerId(0)), expected);
            let observation = Observation::for_player(scenario.game(), PlayerId(0));
            assert_eq!(observation.agent.no_maximum_hand_size, expected.is_none());
        }
    }

    for _ in 0..7 {
        force_new_card_in_hand(&mut s, 0, "Plains");
    }
    let exiled = s.zone_size(0, ZoneType::Exile);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(hand(&s, 0).len(), 5);
    assert_eq!(s.zone_size(0, ZoneType::Exile), exiled + 2);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
}

/// "If a card or token would be put into your graveyard from anywhere,
/// exile it instead" reads ownership (CR 400.3): the controller's dying
/// creature and token, resolved spell and the enchantment itself are
/// exiled; the opponent's creature dies normally. A spell its owner casts
/// to destroy Necrodominance goes to the graveyard, because Necrodominance
/// has left by the time the spell finishes resolving (CR 608.2n).
#[test]
fn necrodominance_exiles_what_its_controller_owns_instead_of_the_graveyard() {
    let mut s = necrodominance_setup(&["Gray Ogre", "Disenchant", "Lightning Bolt"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mine_card = card_of(&s, mine);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs_card = card_of(&s, theirs);
    let token = s
        .game_mut()
        .create_token("token.saproling", PlayerId(0))
        .unwrap();

    bolt(&mut s, mine);
    bolt(&mut s, theirs);
    bolt(&mut s, token);
    settle(&mut s);
    assert_eq!(zone_of(&s, mine_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Graveyard));
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    // The Ogre and the three Lightning Bolts; the token ceased to exist.
    assert_eq!(s.zone_size(0, ZoneType::Exile), 4);

    let disenchant = force_new_card_in_hand(&mut s, 0, "Disenchant");
    cast_card(&mut s, disenchant);
    s.choose_target_named("Necrodominance");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Necrodominance")
        .is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Exile), 5, "Necrodominance");
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1, "Disenchant");
}

/// "You may pay any amount of life. If you do, draw that many cards"
/// (CR 119.4): one offer per payable amount from zero, the payment is a
/// life loss, and drawing follows.
#[test]
fn necrodominance_pays_any_amount_of_life_to_draw_that_many() {
    let mut s = necrodominance_setup(&[]);
    to_life_payment(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let labels = offer_labels(&s);
    assert_eq!(labels.len(), 21);
    assert_eq!(
        (labels[0].as_str(), labels[20].as_str()),
        ("Pay 0 life", "Pay 20 life")
    );

    let mut five = s.clone();
    let index = labels.iter().position(|l| l == "Pay 5 life").unwrap();
    let (cards, deck) = (hand(&five, 0).len(), library(&five, 0).len());
    five.step_action(index);
    settle(&mut five);
    assert_eq!(five.life(0), 15);
    assert_eq!(hand(&five, 0).len(), cards + 5);
    assert_eq!(library(&five, 0).len(), deck - 5);

    let mut nothing = s.clone();
    nothing.step_action(0);
    settle(&mut nothing);
    assert_eq!((nothing.life(0), hand(&nothing, 0).len()), (20, cards));

    s.step_action(20);
    settle(&mut s);
    assert!(s.game().is_game_over(), "paying all 20 life loses");
}

#[test]
fn necrodominance_projects_paid_life_during_draw_replacement() {
    use crate::support::inspect::assert_execution_tokens;
    use managym::cards::tokens::TokenKind::{Structure, Variant};

    let cards = ["Bard, King of Dale", "Eruth, Tormented Prophet"];
    let mut s = necrodominance_setup(&cards);
    for card in cards {
        s.force_permanent_on_battlefield(0, card);
    }
    to_life_payment(&mut s);
    assert_execution_tokens(&s, &[(Variant, "EntryChoiceKind::LifeToPay")]);
    pay_life(&mut s, 1);
    assert_eq!(s.life(0), 19);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let replacements = offer_labels(&s);
    assert_eq!(replacements.len(), 2);
    assert!(replacements.iter().any(|label| label.contains("Bard")));
    assert!(replacements.iter().any(|label| label.contains("Eruth")));
    assert_execution_tokens(
        &s,
        &[
            (Variant, "EntryChoice::Number"),
            (Structure, "/EntryChoice::Number"),
        ],
    );
}

/// Choose "Pay `amount` life" from the offered amounts, descending into the
/// group of at most 64 that holds it when the amounts are grouped.
fn pay_life(s: &mut Scenario, amount: u32) {
    let leaf = format!("Pay {amount} life");
    let labels = offer_labels(s);
    assert!(labels.len() <= 64, "{labels:?}");
    if let Some(index) = labels.iter().position(|label| *label == leaf) {
        s.step_action(index);
        return;
    }
    let group = labels
        .iter()
        .position(|label| {
            label
                .strip_prefix("Pay ")
                .and_then(|l| l.strip_suffix(" life"))
                .and_then(|l| l.split_once(" through "))
                .is_some_and(|(lo, hi)| {
                    (lo.parse::<u32>().unwrap()..=hi.parse::<u32>().unwrap()).contains(&amount)
                })
        })
        .unwrap_or_else(|| panic!("{amount} not offered: {labels:?}"));
    s.step_action(group);
    pay_life(s, amount);
}

/// A life total that can't change pays only zero (CR 119.8), so no choice
/// is offered and nothing is drawn. Above 63 life the amounts are offered
/// in groups of at most 64, and every amount up to the life total is
/// payable (CR 119.4), past 255 included.
#[test]
fn necrodominance_life_payment_respects_locked_and_large_life_totals() {
    let mut locked = necrodominance_setup(&[]);
    player_effect(
        &mut locked,
        0,
        Modification::LifeTotalCantChange,
        EffectDuration::Indefinite,
    );
    let cards = hand(&locked, 0).len();
    locked.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!((locked.life(0), hand(&locked, 0).len()), (20, cards));

    let mut rich = necrodominance_setup(&[]);
    rich.game_mut().scenario_set_life(PlayerId(0), 100);
    to_life_payment(&mut rich);
    let cards = hand(&rich, 0).len();
    pay_life(&mut rich, 75);
    settle(&mut rich);
    assert_eq!((rich.life(0), hand(&rich, 0).len()), (25, cards + 75));

    for amount in [256, 300] {
        let mut richer = necrodominance_setup(&[]);
        richer.game_mut().scenario_set_life(PlayerId(0), 300);
        to_life_payment(&mut richer);
        let top = offer_labels(&richer).last().cloned().unwrap();
        assert!(top.ends_with(" 300 life"), "{top}");
        pay_life(&mut richer, amount);
        settle(&mut richer);
        assert_eq!(richer.life(0), 300 - amount as i32);
    }
}

fn consign_setup() -> Scenario {
    five_color_setup(&[
        "Consign to Memory",
        "Monastery Swiftspear",
        "Shivan Dragon",
        "Sol Ring",
        "Lightning Bolt",
    ])
}

/// Build a stack, bottom to top: Sol Ring (a colorless spell), Monastery
/// Swiftspear's prowess trigger, Shivan Dragon's firebreathing activation,
/// Lightning Bolt (a red spell) at the opponent and its prowess trigger.
fn consign_stack(s: &mut Scenario) -> ObjectId {
    s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    cast(s, "Sol Ring");
    spend_colorless(s);
    activate(s, dragon, 0);
    cast(s, "Lightning Bolt");
    target_opponent(s);
    stack_spell_card(s, "Sol Ring")
}

/// The ids of the stacked triggered abilities, newest first.
fn stacked_triggers(s: &Scenario) -> Vec<Target> {
    s.game()
        .state
        .stack_objects
        .iter()
        .rev()
        .filter(|object| matches!(object, StackObject::TriggeredAbility(_)))
        .map(|object| Target::StackAbility(object.id()))
        .collect()
}

/// Take the offer whose label contains `text`.
fn choose_labeled(s: &mut Scenario, text: &str) {
    let labels = offer_labels(s);
    let index = labels
        .iter()
        .position(|label| label.contains(text))
        .unwrap_or_else(|| panic!("no offer with {text:?}: {labels:?}"));
    s.step_action(index);
}

/// Pay a pending {U} from blue when the payment is still open.
fn spend_blue(s: &mut Scenario) {
    if let Some(index) = offer_labels(s)
        .iter()
        .position(|label| label.starts_with("Spend {U}"))
    {
        s.step_action(index);
    }
}

fn swiftspear_power(s: &Scenario) -> i32 {
    let swiftspear = permanent_named(s, "Monastery Swiftspear");
    s.game().characteristics(swiftspear).power
}

/// "Counter target triggered ability or colorless spell" (CR 113.3c,
/// 105.2c): both prowess triggers and Sol Ring are offered; Shivan Dragon's
/// activated ability and the red Lightning Bolt are not. Countering Sol
/// Ring leaves the rest of the stack to resolve.
#[test]
fn consign_to_memory_targets_triggered_abilities_and_colorless_spells() {
    let mut s = consign_setup();
    let sol_ring = consign_stack(&mut s);
    let mut expected = stacked_triggers(&s);
    cast(&mut s, "Consign to Memory");
    choose_mode(&mut s, 0);
    expected.push(Target::StackSpell(sol_ring));
    assert_eq!(offered_targets(&s), expected);
    assert!(s.choose_target(Target::StackSpell(sol_ring)));
    spend_blue(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, sol_ring), Some(ZoneType::Graveyard));
    assert!(s.battlefield_permanents_named(0, "Sol Ring").is_empty());
    assert_eq!(s.life(1), 17, "Lightning Bolt resolved");
    assert_eq!(swiftspear_power(&s), 4, "three prowess triggers resolved");
}

#[test]
fn consign_to_memory_rechecks_the_chosen_replicate_payment() {
    let mut s = consign_setup();
    let ring = consign_stack(&mut s);
    s.set_player_mana_pool(0, "3U");
    cast(&mut s, "Consign to Memory");
    let maximum = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::ChooseMode { mode: 3, .. }))
        .unwrap();

    // The issued count is now one beyond what this caster can pay.
    s.set_player_mana_pool(0, "2U");
    let error = s.game_mut().step(maximum).unwrap_err();
    assert_eq!(error.0, "illegal value of X");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::StackSpell(ring)));
}

/// Replicate {1} copies Consign to Memory once; the copy takes a new
/// target, Lightning Bolt's prowess trigger, while the original counters
/// Sol Ring.
#[test]
fn consign_to_memory_replicate_copy_retargets_a_triggered_ability() {
    let mut s = consign_setup();
    let sol_ring = consign_stack(&mut s);
    let bolt_prowess = stacked_triggers(&s)[0];
    cast(&mut s, "Consign to Memory");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::StackSpell(sol_ring)));
    spend_blue(&mut s);
    choose_labeled(&mut s, "Whenever you cast");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(bolt_prowess));
    settle(&mut s);
    assert_eq!(zone_of(&s, sol_ring), Some(ZoneType::Graveyard));
    assert_eq!(
        swiftspear_power(&s),
        3,
        "Sol Ring's and Consign's prowess resolved; Bolt's was countered"
    );
}

/// Replicate is a triggered ability (CR 702.56a), so the opponent's own
/// Consign to Memory can counter it: no copy is made and the original
/// still counters Sol Ring.
#[test]
fn consign_to_memory_counters_another_consigns_replicate_trigger() {
    let mut s = consign_setup();
    let sol_ring = consign_stack(&mut s);
    let theirs = force_new_card_in_hand(&mut s, 1, "Consign to Memory");
    cast(&mut s, "Consign to Memory");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::StackSpell(sol_ring)));
    spend_blue(&mut s);
    choose_labeled(&mut s, "Whenever you cast");
    let replicate = stacked_triggers(&s)[0];
    s.pass_priority();
    cast_card(&mut s, theirs);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(replicate));
    spend_blue(&mut s);
    resolve_top(&mut s);
    assert!(!stacked_triggers(&s).contains(&replicate));
    settle(&mut s);
    assert_eq!(zone_of(&s, sol_ring), Some(ZoneType::Graveyard));
    assert_eq!(
        swiftspear_power(&s),
        4,
        "all three prowess triggers resolved"
    );
}

/// A creature Necrodominance exiles instead of putting into its owner's
/// graveyard never dies (CR 700.4), so only the opponent's creature
/// triggers a "whenever another creature dies" ability. An injected life
/// trigger stands in for The Meathook Massacre.
#[test]
fn necrodominance_exiled_creatures_do_not_die() {
    use crate::support::game::inject_ability;
    use managym::state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        predicate::CardPredicate,
    };

    let mut s = necrodominance_setup(&["Gray Ogre", "Lightning Bolt"]);
    let necro = card_of(&s, permanent_named(&s, "Necrodominance"));
    inject_ability(
        &mut s,
        necro,
        Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::another(CardPredicate::creature())),
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        },
    );
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mine_card = card_of(&s, mine);
    bolt(&mut s, mine);
    settle(&mut s);
    assert_eq!(zone_of(&s, mine_card), Some(ZoneType::Exile));
    s.assert_life(0, 20);
    bolt(&mut s, theirs);
    settle(&mut s);
    s.assert_life(0, 21);

    // Necrodominance says "If a card or token would be put into your graveyard
    // from anywhere, exile it instead": your token is exiled without dying
    // (CR 700.4), while an opponent's token still dies and triggers dies.
    let my_token = s
        .game_mut()
        .create_token("token.saproling", PlayerId(0))
        .unwrap();
    let their_token = s
        .game_mut()
        .create_token("token.saproling", PlayerId(1))
        .unwrap();
    bolt(&mut s, my_token);
    settle(&mut s);
    s.assert_life(0, 21);
    bolt(&mut s, their_token);
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn countering_a_replicated_spell_or_its_copy_leaves_the_other_on_the_stack() {
    use crate::support::{
        inspect::{now, top_spell},
        play::{choose, pay_rest},
    };

    let mut s = five_color_setup(&["Consign to Memory", "Counterspell", "Sol Ring"]);
    let ring = cast(&mut s, "Sol Ring");
    spend_colorless(&mut s);
    let target = Target::StackSpell(now(&s, ring));
    let original = cast(&mut s, "Consign to Memory");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(target));
    pay_rest(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    let original = now(&s, original);
    let copy = top_spell(&s).object;
    assert_ne!(copy, original);
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    for (countered, survivor) in [(original, copy), (copy, original)] {
        let mut branch = s.clone();
        branch.pass_priority();
        cast_card(&mut branch, counter);
        assert!(branch.choose_target(Target::StackSpell(countered)));
        pay_rest(&mut branch);
        resolve_top(&mut branch);
        assert_eq!(top_spell(&branch).object, survivor);
        assert_eq!(zone_of(&branch, ring), Some(ZoneType::Stack));
        settle(&mut branch);
        assert_eq!(zone_of(&branch, ring), Some(ZoneType::Graveyard));
    }
}

/// Harbinger of the Seas: nonbasic lands become Islands; basics keep their type.
#[test]
fn harbinger_of_the_seas_makes_nonbasic_lands_islands() {
    let mut s = five_color_setup(&["Harbinger of the Seas", "Dark Depths", "Forest"]);
    s.force_permanent_on_battlefield(0, "Harbinger of the Seas");
    let depths = s.force_permanent_on_battlefield(1, "Dark Depths");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let subtypes = |s: &Scenario, id| -> Vec<String> {
        s.game()
            .characteristics(id)
            .subtypes
            .iter()
            .cloned()
            .collect()
    };
    assert_eq!(subtypes(&s, depths), ["Island"]);
    assert_eq!(subtypes(&s, forest), ["Forest"]);
}

/// Harbinger of the Seas: a nonbasic land loses its other land types and
/// abilities, but keeps its name and legendary supertype.
#[test]
fn harbinger_of_the_seas_keeps_the_name_and_supertype_of_the_lands_it_changes() {
    let mut s = five_color_setup(&["Harbinger of the Seas", "Dark Depths"]);
    s.force_permanent_on_battlefield(0, "Harbinger of the Seas");
    let depths = s.force_permanent_on_battlefield(1, "Dark Depths");
    let characteristics = s.game().characteristics(depths);
    assert!(characteristics.is_legendary);
    assert!(!characteristics.name_set);
    assert!(characteristics.abilities_lost);
    assert_eq!(s.battlefield_permanents_named(1, "Dark Depths"), [depths]);
}

/// Harbinger of the Seas losing its abilities does not stop it: subtype changes
/// apply before ability removal (CR 613.1d, 613.1f), whatever the timestamps.
#[test]
fn harbinger_of_the_seas_keeps_making_islands_after_losing_its_abilities() {
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&["Harbinger of the Seas", "Dark Depths"]);
    let harbinger = s.force_permanent_on_battlefield(0, "Harbinger of the Seas");
    let depths = s.force_permanent_on_battlefield(1, "Dark Depths");
    crate::support::game::until_end_of_turn(&mut s, harbinger, Modification::LoseAllAbilities);
    let characteristics = s.game().characteristics(depths);
    assert_eq!(
        characteristics.subtypes.iter().cloned().collect::<Vec<_>>(),
        ["Island"]
    );
}
