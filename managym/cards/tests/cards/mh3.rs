//! Modern Horizons 3 card behavior.

use crate::support::{
    game::{five_color_setup, force_new_card_in_hand, move_card, player_effect, Scenario},
    inspect::{hand, library, offer_labels, offered_targets, stack_spell_card, zone_of},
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
        effect::{EffectDuration, Modification},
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

fn zone_len(s: &Scenario, player: usize, zone: ZoneType) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(zone, PlayerId(player))
        .len()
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
    let necrodominance = s.battlefield_permanents_named(0, "Necrodominance")[0];
    let object = s.game().state.permanents[necrodominance]
        .as_ref()
        .unwrap()
        .object;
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
    let mut s = necrodominance_setup(&["Proft's Eidetic Memory"]);
    assert_eq!(s.game().maximum_hand_size(PlayerId(0)), Some(5));

    let mut later_memory = s.clone();
    later_memory.force_permanent_on_battlefield(0, "Proft's Eidetic Memory");
    assert_eq!(later_memory.game().maximum_hand_size(PlayerId(0)), None);

    let mut earlier_memory = necrodominance_setup(&["Proft's Eidetic Memory"]);
    let necrodominance = earlier_memory.battlefield_permanents_named(0, "Necrodominance")[0];
    let object = earlier_memory.game().state.permanents[necrodominance]
        .as_ref()
        .unwrap()
        .object;
    move_card(&mut earlier_memory, object, ZoneType::Library);
    earlier_memory.force_permanent_on_battlefield(0, "Proft's Eidetic Memory");
    earlier_memory.force_permanent_on_battlefield(0, "Necrodominance");
    assert_eq!(
        earlier_memory.game().maximum_hand_size(PlayerId(0)),
        Some(5)
    );

    let mut later_reduction = s.clone();
    player_effect(
        &mut later_reduction,
        0,
        Modification::ModifyMaxHandSize(-3),
        EffectDuration::Indefinite,
    );
    assert_eq!(
        later_reduction.game().maximum_hand_size(PlayerId(0)),
        Some(2)
    );
    let mut later_unlimited = s.clone();
    player_effect(
        &mut later_unlimited,
        0,
        Modification::NoMaximumHandSize,
        EffectDuration::Indefinite,
    );
    assert_eq!(later_unlimited.game().maximum_hand_size(PlayerId(0)), None);
    let observed = |s: &Scenario| {
        Observation::for_player(s.game(), PlayerId(0))
            .agent
            .no_maximum_hand_size
    };
    assert!(observed(&later_unlimited));

    let mut earlier_reduction = five_color_setup(&["Necrodominance"]);
    player_effect(
        &mut earlier_reduction,
        0,
        Modification::ModifyMaxHandSize(-3),
        EffectDuration::Indefinite,
    );
    earlier_reduction.force_permanent_on_battlefield(0, "Necrodominance");
    assert_eq!(
        earlier_reduction.game().maximum_hand_size(PlayerId(0)),
        Some(5)
    );
    let mut earlier_unlimited = five_color_setup(&["Necrodominance"]);
    player_effect(
        &mut earlier_unlimited,
        0,
        Modification::NoMaximumHandSize,
        EffectDuration::Indefinite,
    );
    earlier_unlimited.force_permanent_on_battlefield(0, "Necrodominance");
    assert_eq!(
        earlier_unlimited.game().maximum_hand_size(PlayerId(0)),
        Some(5)
    );
    assert!(
        !observed(&earlier_unlimited),
        "the later setting replaced it"
    );

    for _ in 0..7 {
        force_new_card_in_hand(&mut s, 0, "Plains");
    }
    let exiled = zone_len(&s, 0, ZoneType::Exile);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(hand(&s, 0).len(), 5);
    assert_eq!(zone_len(&s, 0, ZoneType::Exile), exiled + 2);
    assert_eq!(zone_len(&s, 0, ZoneType::Graveyard), 0);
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
    let mine_card = s.game().state.permanents[mine].as_ref().unwrap().object;
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs_card = s.game().state.permanents[theirs].as_ref().unwrap().object;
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
    assert_eq!(zone_len(&s, 0, ZoneType::Graveyard), 0);
    // The Ogre and the three Lightning Bolts; the token ceased to exist.
    assert_eq!(zone_len(&s, 0, ZoneType::Exile), 4);

    let disenchant = force_new_card_in_hand(&mut s, 0, "Disenchant");
    cast_card(&mut s, disenchant);
    let necrodominance = s.battlefield_permanents_named(0, "Necrodominance")[0];
    assert!(
        s.choose_target(managym::state::game_object::Target::Permanent(
            necrodominance
        ))
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Necrodominance")
        .is_empty());
    assert_eq!(zone_len(&s, 0, ZoneType::Exile), 5, "Necrodominance");
    assert_eq!(zone_len(&s, 0, ZoneType::Graveyard), 1, "Disenchant");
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

    let mut all = s.clone();
    all.step_action(20);
    settle(&mut all);
    assert!(all.game().is_game_over(), "paying all 20 life loses");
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
    if offer_labels(s)
        .iter()
        .any(|label| label.starts_with("Spend {U}"))
    {
        choose_labeled(s, "Spend {U}");
    }
}

fn swiftspear_power(s: &Scenario) -> i32 {
    let swiftspear = s.battlefield_permanents_named(0, "Monastery Swiftspear")[0];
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
    let triggers = stacked_triggers(&s);
    cast(&mut s, "Consign to Memory");
    choose_mode(&mut s, 0);
    let mut expected = triggers.clone();
    expected.push(Target::StackSpell(sol_ring));
    assert_eq!(offered_targets(&s), expected);
    assert!(s.choose_target(Target::StackSpell(sol_ring)));
    spend_blue(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, sol_ring), Some(ZoneType::Graveyard));
    assert!(s.battlefield_permanents_named(0, "Sol Ring").is_empty());
    assert_eq!(
        s.game().state.players[1].life,
        17,
        "Lightning Bolt resolved"
    );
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
