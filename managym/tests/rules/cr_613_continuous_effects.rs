//! CR 611 / 613: continuous effects from resolved spells and abilities are
//! records on `GameState::effects`. Layer 6 applies them by timestamp
//! (CR 613.7), each duration ends at its boundary (CR 514.2, CR 400.7), and
//! the records are hashed and forked like the rest of the match state.

use managym::state::cost_modification::{CostModification, CostSubject};
use managym::state::{ability::PaymentCost, payment::How};
use std::sync::Arc;

use managym::{
    agent::action::ActionSpaceKind,
    flow::turn::StepKind,
    state::{
        ability::{Actor, Aggregate, EffectValue, ObjectProperty, ObjectSelector},
        card::{Keyword, Keywords},
        effect::{Affected, CopyException, EffectDuration, MaxHandSize, Modification},
        game_object::{PermanentId, PlayerId},
        zone::ZoneType,
    },
};

use crate::support::game::*;
use crate::support::inspect::{card_of, keywords, permanent, permanent_of, zone_of};
use crate::support::play::equip_hammer;
use managym::state::game_object::ObjectKind;

/// Player 0's Gray Ogre (no printed keywords) in player 0's main phase.
fn ogre_scenario() -> (Scenario, PermanentId) {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        613_007,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    (s, ogre)
}

fn flying() -> Modification {
    Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))
}

fn copy_until_end_of_turn(
    s: &mut Scenario,
    subject: &str,
    original: &str,
    exceptions: Vec<CopyException<EffectValue>>,
) {
    use crate::support::play::{cast_card, resolve_top, spend_colorless};
    use managym::state::{
        ability::{Effect, ObjectClause},
        predicate::CardPredicate,
    };

    let named = |name: &str| {
        ObjectSelector::each(ObjectClause::permanent(CardPredicate {
            named: Some(name.into()),
            ..Default::default()
        }))
    };
    let spell = move_to_hand(s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::BecomeCopy {
        what: named(subject),
        of: named(original),
        exceptions,
        retain_ability: false,
        duration: Some(EffectDuration::EndOfTurn),
    }]
    .into();
    s.set_player_mana_pool(0, "2WW");
    cast_card(s, spell);
    spend_colorless(s);
    resolve_top(s);
}

#[test]
fn cr_613_7a_hammer_renewal_preserves_older_and_newer_granted_statics() {
    use managym::state::{card::StaticScope, predicate::CardPredicate};

    let mut s = five_color_setup(&["Colossus Hammer", "Gray Ogre", "Runeclaw Bear"]);
    let grant = |s: &mut Scenario, modification| {
        let source = s.force_permanent_on_battlefield(0, "Mountain");
        let object = card_of(s, source);
        s.game_mut().state[object].statics = vec![continuous(
            StaticScope::all(CardPredicate {
                named: Some("Colossus Hammer".into()),
                ..Default::default()
            }),
            vec![Modification::GrantStatic(Box::new(continuous(
                StaticScope::Attached,
                vec![modification],
            )))],
        )];
        source
    };
    grant(
        &mut s,
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    );
    let remove_reach = grant(
        &mut s,
        Modification::LoseKeywords(Keywords::of(&[Keyword::Reach])),
    );
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    equip_hammer(&mut s, hammer, ogre);
    assert_eq!(
        keywords(&s, ogre),
        Keywords::default(),
        "older flying grant precedes the Hammer's removal"
    );
    let add_reach = grant(
        &mut s,
        Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
    );
    assert!(keywords(&s, ogre).has(Keyword::Reach));
    // Model renewal of the grantor in its existing slot. The two reach
    // effects now sort in reverse slot order when the Hammer moves them together.
    assert!(remove_reach.0 < add_reach.0);
    let renewed = s.game_mut().state.id_gen.next_timestamp();
    s.game_mut().state.permanents[remove_reach]
        .as_mut()
        .unwrap()
        .timestamp = renewed;
    assert_eq!(keywords(&s, ogre), Keywords::default());
    equip_hammer(&mut s, hammer, bear);
    assert_eq!(keywords(&s, bear), Keywords::default());
}

#[test]
fn cr_613_7a_granted_static_keeps_its_timestamp_when_host_becomes_a_copy() {
    use crate::support::play::{cast, choose_mode, settle, spend_colorless};
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&[
        "Colossus Hammer",
        "Gray Ogre",
        "Rune of Flight",
        "Emerald Charm",
        "Goldvein Pick",
        "Day of Judgment",
    ]);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Goldvein Pick");

    equip_hammer(&mut s, hammer, ogre);

    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Rune of Flight");
    assert!(s.choose_target(Target::Permanent(hammer)));
    spend_colorless(&mut s);
    settle(&mut s);
    let has_flying = |s: &Scenario| keywords(s, ogre).has(Keyword::Flying);
    assert!(has_flying(&s));

    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(!has_flying(&s));

    copy_until_end_of_turn(&mut s, "Colossus Hammer", "Goldvein Pick", vec![]);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert!(
        !has_flying(&s),
        "copying the Equipment does not make the Rune's grant newer than the Charm's removal"
    );

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(ogre).pt(), (12, 12));
    assert!(has_flying(&s));
}

#[test]
fn cr_613_7c_entry_keyword_counter_keeps_its_timestamp_on_attach() {
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Colossus Hammer", "Gray Ogre"]);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    // Entry counters have no separate placement timestamp.
    s.game_mut().state.permanents[hammer]
        .as_mut()
        .unwrap()
        .counters
        .change(CounterKind::Trample, 1);
    let trample = |s: &Scenario| keywords(s, hammer).has(Keyword::Trample);
    assert!(trample(&s));
    indefinitely(
        &mut s,
        hammer,
        Modification::LoseKeywords(Keywords::of(&[Keyword::Trample])),
    );
    assert!(!trample(&s));

    equip_hammer(&mut s, hammer, ogre);
    assert_eq!(s.game().characteristics(ogre).pt(), (12, 12));
    assert!(!trample(&s));
}

#[test]
fn cr_613_7e_a_live_copy_renews_the_copied_hammers_statics_on_attach() {
    use managym::agent::{
        observation::Observation,
        observation_encoder::{FactKind, ObservationEncoderConfig},
        observation_layout::{fact, permanent},
        observation_rows::InputRows,
    };
    use managym::state::card::CardType;

    let mut s = five_color_setup(&["Colossus Hammer", "Gray Ogre", "Day of Judgment"]);
    let copy = s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    copy_until_end_of_turn(
        &mut s,
        "Mountain",
        "Colossus Hammer",
        vec![CopyException::AddTypes(vec![CardType::Enchantment])],
    );
    let copy_object = s.game().permanent_object(copy).unwrap();
    let (_, acquired) = s.game().state.effects.copy_on(copy_object).unwrap();

    indefinitely(&mut s, ogre, flying());
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    equip_hammer(&mut s, copy, ogre);
    let view = s.game().characteristics(ogre);
    assert_eq!(view.pt(), (12, 12));
    assert!(!view.keywords.has(Keyword::Flying));

    let obs = Observation::for_player(s.game(), PlayerId(0));
    let id = permanent(&s, copy).id.0 as i32;
    let (slot, copy) = obs
        .agent_permanents
        .iter()
        .enumerate()
        .find(|(_, p)| p.id == id)
        .unwrap();
    assert!(copy.timestamp() > acquired.0 as i32);
    assert_eq!(
        copy.copy.as_ref().unwrap().exceptions[0].timestamp,
        acquired.0 as i32,
        "attachment renews the permanent, not its layer-1 copy record"
    );
    let rows = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    let fact = rows
        .rows("facts")
        .into_iter()
        .find(|row| row[fact::KIND] == FactKind::Copy as u8 as f32)
        .unwrap();
    assert_eq!(
        fact[fact::TIMESTAMP],
        rows.row("agent_permanents", slot)[permanent::TIMESTAMP]
    );
}

fn indefinitely(s: &mut Scenario, id: PermanentId, modification: Modification) {
    let affected = s.game().affected_permanent(id).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        modification,
        EffectDuration::Indefinite,
    );
}

#[test]
fn empty_effect_batch_keeps_cached_characteristics_but_allocates_a_timestamp() {
    let (mut s, ogre) = ogre_scenario();
    let before = s.game().characteristics(ogre);
    let hash = s.game().state.deterministic_hash();
    s.game_mut()
        .apply_continuous(None, PlayerId(0), [], flying(), EffectDuration::EndOfTurn);
    assert!(s.game().state.effects.is_empty());
    assert!(Arc::ptr_eq(&before, &s.game().characteristics(ogre)));
    assert_ne!(hash, s.game().state.deterministic_hash());
}

/// CR 613.7: a loss of all abilities removes grants with earlier timestamps
/// only; a later grant applies.
#[test]
fn cr_613_7_a_grant_later_than_ability_loss_applies_and_an_earlier_one_does_not() {
    let (mut later_grant, ogre) = ogre_scenario();
    until_end_of_turn(&mut later_grant, ogre, Modification::LoseAllAbilities);
    until_end_of_turn(&mut later_grant, ogre, flying());
    assert!(later_grant.game().characteristics(ogre).abilities_lost);
    assert!(later_grant
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Flying));

    let (mut earlier_grant, ogre) = ogre_scenario();
    until_end_of_turn(&mut earlier_grant, ogre, flying());
    until_end_of_turn(&mut earlier_grant, ogre, Modification::LoseAllAbilities);
    assert!(earlier_grant.game().characteristics(ogre).abilities_lost);
    assert!(!earlier_grant
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Flying));
}

/// CR 514.2: "until end of turn" records end in the cleanup step; the
/// permanent's characteristics return to its printed ones.
#[test]
fn cr_514_2_an_end_of_turn_record_ends_at_cleanup() {
    let (mut s, ogre) = ogre_scenario();
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: 2,
            toughness: 1,
        },
    );
    indefinitely(&mut s, ogre, flying());
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 3));
    assert_eq!(s.game().effects_on(ogre).count(), 2);

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    let remaining: Vec<_> = s
        .game()
        .effects_on(ogre)
        .map(|effect| (effect.modification.clone(), effect.duration))
        .collect();
    assert_eq!(
        remaining,
        [(flying(), EffectDuration::Indefinite)],
        "an indefinite record outlives cleanup"
    );
}

/// CR 400.7: an indefinite record on an object ends when it changes zones; the
/// card returns as a new object with no records.
#[test]
fn cr_400_7_an_indefinite_record_ends_when_its_object_changes_zones() {
    let (mut s, ogre) = ogre_scenario();
    indefinitely(&mut s, ogre, flying());
    let old = s.game().affected_permanent(ogre).unwrap();
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Flying));

    let object = card_of(&s, ogre);
    let object = move_card(&mut s, object, ZoneType::Hand);
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    let returned = permanent_of(&s, object).expect("returned");
    assert_ne!(s.game().affected_permanent(returned), Some(old));
    assert!(s.game().state.effects.is_empty());
    assert_eq!(s.game().effects_on(returned).count(), 0);
    assert!(!s
        .game()
        .characteristics(returned)
        .keywords
        .has(Keyword::Flying));
}

/// Records are match state: restoring a fork snapshot removes a record
/// applied after it and restores records a zone change ended after it.
#[test]
fn fork_restore_restores_continuous_effect_records_and_the_state_hash() {
    let (s, ogre) = ogre_scenario();
    let mut branch = s.game().clone();
    let effects = branch.state.effects.clone();
    let hash = branch.state.deterministic_hash();

    let mark = branch.clone();
    let affected = branch.affected_permanent(ogre).unwrap();
    branch.apply_continuous(
        None,
        PlayerId(0),
        [affected],
        flying(),
        EffectDuration::EndOfTurn,
    );
    assert_ne!(branch.state.effects, effects);
    assert_ne!(branch.state.deterministic_hash(), hash);
    branch = mark;
    assert_eq!(branch.state.effects, effects);
    assert_eq!(branch.state.deterministic_hash(), hash);
    assert!(!branch.characteristics(ogre).keywords.has(Keyword::Flying));

    branch.apply_continuous(
        None,
        PlayerId(0),
        [affected],
        flying(),
        EffectDuration::Indefinite,
    );
    let effects = branch.state.effects.clone();
    let hash = branch.state.deterministic_hash();
    let mark = branch.clone();
    let object = branch.state.permanents[ogre].as_ref().unwrap().object;
    branch.move_object(object, ZoneType::Hand);
    assert!(branch.state.effects.is_empty());
    branch = mark;
    assert_eq!(branch.state.effects, effects);
    assert_eq!(branch.state.deterministic_hash(), hash);
    assert!(branch.characteristics(ogre).keywords.has(Keyword::Flying));
}

/// Equal games with equal records hash equally; the records are part of the
/// hash.
#[test]
fn equal_records_give_equal_deterministic_hashes() {
    let build = |records: bool| {
        let (mut s, ogre) = ogre_scenario();
        if records {
            until_end_of_turn(&mut s, ogre, Modification::LoseAllAbilities);
            until_end_of_turn(&mut s, ogre, flying());
            player_effect(
                &mut s,
                1,
                Modification::MaxHandSize(MaxHandSize::Unlimited),
                EffectDuration::Indefinite,
            );
        }
        s
    };
    let (first, second) = (build(true), build(true));
    assert_eq!(first.game().state.effects, second.game().state.effects);
    assert_eq!(
        first.game().state.deterministic_hash(),
        second.game().state.deterministic_hash()
    );
    assert_ne!(
        first.game().state.deterministic_hash(),
        build(false).game().state.deterministic_hash()
    );
    assert!(first
        .game()
        .state
        .effects
        .iter()
        .any(|effect| effect.affected == Affected::Player(PlayerId(1))));
}

#[test]
fn maximum_hand_size_adjustments_add_until_the_next_setting() {
    let (mut s, _) = ogre_scenario();
    for (change, expected) in [
        (MaxHandSize::Adjust(-9), Some(0)),
        (MaxHandSize::Adjust(3), Some(1)),
        (MaxHandSize::Unlimited, None),
        (MaxHandSize::Adjust(5), None),
        (MaxHandSize::Set(4), Some(4)),
        (MaxHandSize::Adjust(-3), Some(1)),
    ] {
        player_effect(
            &mut s,
            0,
            Modification::MaxHandSize(change),
            EffectDuration::Indefinite,
        );
        assert_eq!(s.game().maximum_hand_size(PlayerId(0)), expected);
        assert_eq!(s.game().maximum_hand_size(PlayerId(1)), Some(7));
    }
}

/// CR 205.4, 704.5j: a permanent that isn't legendary through an effect is
/// outside the legend rule while the effect lasts.
#[test]
fn a_nonlegendary_record_exempts_its_permanent_from_the_legend_rule() {
    let mut s = ur_lessons_setup();
    let first = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    until_end_of_turn(&mut s, first, Modification::Nonlegendary);
    let second = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    s.pass_priority();
    assert_ne!(s.action_space().kind, ActionSpaceKind::LegendRule);
    for id in [first, second] {
        assert_eq!(zone_of(&s, card_of(&s, id)), Some(ZoneType::Battlefield));
    }
}

/// One shared record per effect, however many keywords and objects it covers.
#[test]
fn shared_effects_admit_many_memberships_without_changing_rules_records() {
    use managym::agent::{
        observation::Observation, observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows,
    };
    for (activations, targets) in [(7, 10), (9, 15)] {
        let (mut s, _) = ogre_scenario();
        let objects: Vec<_> = (0..targets)
            .map(|_| s.force_permanent_on_battlefield(1, "Mountain"))
            .collect();
        let affected: Vec<_> = objects
            .iter()
            .map(|id| s.game().affected_permanent(*id).unwrap())
            .collect();
        for _ in 0..activations {
            s.game_mut().apply_continuous(
                None,
                PlayerId(0),
                affected.iter().copied(),
                Modification::LoseKeywords(Keywords::of(&[
                    Keyword::Hexproof,
                    Keyword::Indestructible,
                ])),
                EffectDuration::EndOfTurn,
            );
        }
        let before = s.game().state.deterministic_hash();
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(s.game(), viewer);
            let shared = obs.shared_effects.as_ref().unwrap();
            assert_eq!(shared.len(), activations);
            assert!(
                shared
                    .iter()
                    .all(|effect| effect.effect.keywords.len() == 2
                        && effect.members.len() == targets)
            );
            let encoded = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
            assert_eq!(
                encoded
                    .rows("effects")
                    .into_iter()
                    .filter(|row| row[17] == 1.0)
                    .count(),
                activations
            );
            assert_eq!(
                encoded
                    .rows("effect_members")
                    .into_iter()
                    .filter(|row| row[0] > 0.0)
                    .count(),
                activations * targets
            );
            let mut orders: Vec<_> = shared
                .iter()
                .flat_map(|record| record.members.iter().map(|member| member.order))
                .collect();
            orders.sort_unstable();
            assert_eq!(orders, (0..activations * targets).collect::<Vec<_>>());
        }
        assert_eq!(s.game().state.effects.iter().count(), activations * targets);
        assert_eq!(s.game().state.deterministic_hash(), before);
    }
}

#[test]
fn shared_effects_preserve_duplicate_additive_memberships_and_later_entrants() {
    use managym::agent::shared_effects::project;
    let (mut s, ogre) = ogre_scenario();
    let affected = s.game().affected_permanent(ogre).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected, affected],
        Modification::ModifyPt {
            power: 1,
            toughness: 1,
        },
        EffectDuration::EndOfTurn,
    );
    let later = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let shared = project(s.game());
    assert_eq!(shared.len(), 1);
    assert_eq!(shared[0].members.len(), 2);
    assert_eq!(shared[0].members[0].target, shared[0].members[1].target);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(s.game().characteristics(later).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(project(s.game()).is_empty());
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

#[test]
fn shared_effects_keep_intervening_grants_and_different_expiries() {
    use managym::agent::shared_effects::project;
    let (mut s, ogre) = ogre_scenario();
    indefinitely(&mut s, ogre, Modification::LoseAllAbilities);
    indefinitely(&mut s, ogre, flying());
    until_end_of_turn(&mut s, ogre, Modification::LoseAllAbilities);
    let shared = project(s.game());
    assert_eq!(shared.len(), 3);
    assert_eq!(shared[0].effect.modification, shared[2].effect.modification);
    assert_ne!(shared[0].effect.duration, shared[2].effect.duration);
    assert!(shared
        .windows(2)
        .all(|pair| pair[0].effect.timestamp < pair[1].effect.timestamp));
    assert!(!s.game().characteristics(ogre).keywords.has(Keyword::Flying));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(project(s.game()).len(), 2);
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Flying));
}

#[test]
fn cr_613_7_hexproof_grant_does_not_restore_the_lost_source_restriction() {
    use managym::state::card::StaticAbility;

    let mut s = five_color_setup(&["Knight of Malice"]);
    let knight = s.force_permanent_on_battlefield(0, "Knight of Malice");
    let from_white = |s: &Scenario| {
        s.game()
            .characteristics(knight)
            .static_abilities
            .iter()
            .any(|ability| matches!(ability, StaticAbility::HexproofFrom(_)))
    };
    let hexproof = Keywords::of(&[Keyword::Hexproof]);
    let has_hexproof = |s: &Scenario| keywords(s, knight).has(Keyword::Hexproof);
    assert!(from_white(&s));
    indefinitely(&mut s, knight, Modification::LoseKeywords(hexproof));
    assert!(!from_white(&s));
    assert!(!has_hexproof(&s));
    indefinitely(&mut s, knight, Modification::AddKeywords(hexproof));
    assert!(has_hexproof(&s));
    assert!(!from_white(&s));
    until_end_of_turn(&mut s, knight, Modification::LoseKeywords(hexproof));
    assert!(!has_hexproof(&s));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(has_hexproof(&s));
    assert!(!from_white(&s));
}

#[test]
fn cr_613_7_keyword_loss_expires_without_hiding_the_intervening_grant() {
    use managym::agent::{
        observation::Observation,
        observation_encoder::ObservationEncoderConfig,
        observation_layout::{effect, permanent},
        observation_rows::InputRows,
    };

    let remove_flying = Modification::LoseKeywords(Keywords::of(&[Keyword::Flying]));
    for name in ["Gray Ogre", "Serra Angel"] {
        let mut s = five_color_setup(&[name]);
        let subject = s.force_permanent_on_battlefield(0, name);
        let id = permanent(&s, subject).id.0;
        assert_eq!(
            keywords(&s, subject).has(Keyword::Flying),
            name == "Serra Angel"
        );
        indefinitely(&mut s, subject, remove_flying.clone());
        indefinitely(&mut s, subject, flying());
        let grant = s.game().effects_on(subject).last().unwrap().timestamp;
        assert!(keywords(&s, subject).has(Keyword::Flying));
        until_end_of_turn(&mut s, subject, remove_flying.clone());

        let check = |s: &Scenario, expected_flying: bool| {
            let game = s.game();
            let records: Vec<_> = game.effects_on(subject).collect();
            assert_eq!(records.len(), if expected_flying { 2 } else { 3 });
            assert_eq!(records[0].modification, remove_flying);
            assert_eq!(records[1].modification, flying());
            assert_eq!(records[1].timestamp, grant);
            if !expected_flying {
                assert_eq!(records[2].modification, remove_flying);
                assert_eq!(records[2].duration, EffectDuration::EndOfTurn);
            }
            assert!(records
                .windows(2)
                .all(|pair| pair[0].timestamp < pair[1].timestamp));
            assert_eq!(
                game.characteristics(subject).keywords.has(Keyword::Flying),
                expected_flying,
                "{name}"
            );

            for viewer in [PlayerId(0), PlayerId(1)] {
                let obs = Observation::for_player(game, viewer);
                let round_trip: Observation = serde_json::from_str(&obs.to_json()).unwrap();
                assert_eq!(round_trip.to_json(), obs.to_json());
                for obs in [&obs, &round_trip] {
                    let (table, permanents) = if viewer == PlayerId(0) {
                        ("agent_permanents", &obs.agent_permanents)
                    } else {
                        ("opponent_permanents", &obs.opponent_permanents)
                    };
                    let (slot, permanent) = permanents
                        .iter()
                        .enumerate()
                        .find(|(_, permanent)| permanent.id == id as i32)
                        .unwrap();
                    assert_eq!(
                        permanent.characteristics.keywords.0.has(Keyword::Flying),
                        expected_flying
                    );
                    let shared = obs.shared_effects.as_ref().unwrap();
                    assert_eq!(shared.len(), records.len());
                    for (row, effect) in shared.iter().zip(&records) {
                        assert_eq!(row.effect.timestamp, effect.timestamp.0 as i32);
                        assert_eq!(row.members.len(), 1);
                    }
                    let rows = InputRows::read(obs, &ObservationEncoderConfig::default()).unwrap();
                    assert_eq!(
                        rows.row(table, slot)[permanent::FLYING],
                        f32::from(u8::from(expected_flying))
                    );
                    let effects = rows.rows("effects");
                    assert_eq!(effects.len(), records.len());
                    assert!(effects
                        .windows(2)
                        .all(|pair| pair[0][effect::TIMESTAMP] < pair[1][effect::TIMESTAMP]));
                }
                let details = game.permanent_details(viewer);
                let grant_timestamp = details[&id]
                    .keyword_grants
                    .as_ref()
                    .and_then(|grants| grants.get("flying"))
                    .and_then(|grant| grant.effect_timestamp);
                assert_eq!(grant_timestamp, expected_flying.then_some(grant.0));
            }
        };
        check(&s, false);
        s.advance_to_active_step(1, StepKind::Upkeep);
        check(&s, true);
    }
}

/// Equal payloads bound to different exact sources have different futures.
#[test]
fn shared_effects_bind_exact_sources_before_and_after_a_zone_change() {
    use managym::agent::{
        observation::Observation, observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows,
    };
    use managym::state::effect::ContinuousEffect;
    let (mut s, target) = ogre_scenario();
    let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let b = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let source_object = card_of(&s, a);
    let affected = s.game().affected_permanent(target).unwrap();
    let mut games = [s.game().clone(), s.game().clone()];
    for (game, source) in games.iter_mut().zip([a, b]) {
        let timestamp = game.state.id_gen.next_timestamp();
        let record = ContinuousEffect {
            timestamp,
            source: Some(game.state[source_object].definition_id),
            controller: PlayerId(0),
            affected,
            modification: flying(),
            duration: EffectDuration::WhileYouControlSource,
            source_object: game.permanent_object(source),
        };
        game.state.effects.push(record);
        assert!(game.characteristics(target).keywords.has(Keyword::Flying));
    }
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observations = games
            .each_ref()
            .map(|game| Observation::for_player(game, viewer));
        let new = ObservationEncoderConfig::default();
        let encoded = observations
            .each_ref()
            .map(|obs| InputRows::read(obs, &new).unwrap());
        assert_ne!(
            encoded[0].row("effects", 0)[12],
            encoded[1].row("effects", 0)[12]
        );
    }
    for game in &mut games {
        game.move_object(source_object, ZoneType::Hand);
    }
    assert!(!games[0]
        .characteristics(target)
        .keywords
        .has(Keyword::Flying));
    assert!(games[1]
        .characteristics(target)
        .keywords
        .has(Keyword::Flying));
}

fn continuous(
    scope: managym::state::card::StaticScope,
    modifications: Vec<Modification<managym::state::ability::EffectValue>>,
) -> managym::state::card::StaticAbility {
    use managym::state::card::{StaticAbility, StaticContinuous};
    StaticAbility::Continuous(StaticContinuous {
        scope,
        condition: None,
        characteristic_defining: false,
        modifications,
    })
}

#[test]
fn cr_613_two_recipients_of_one_static_grant_have_independent_turn_limits() {
    use crate::support::{
        inspect::{counters, observed},
        play::enter_and_settle,
    };
    use managym::state::{
        ability::{Ability, AbilitySet, Effect, TriggerCondition, TriggerSubject},
        card::{CardType, StaticScope},
        permanent::CounterKind,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let recipients =
        ["Gray Ogre", "Hill Giant"].map(|name| s.force_permanent_on_battlefield(0, name));
    let trigger = Ability::Triggered {
        condition: TriggerCondition::OnceEachTurn {
            condition: Box::new(TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::any(CardPredicate::card_type(CardType::Land)),
                per: managym::state::ability::Per::Object,
            }),
        },
        intervening_if: None,
        program: vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::PlusOnePlusOne,
            1,
        )]
        .into(),
    };
    layer_fixture(
        &mut s,
        "Mountain",
        witness(
            "Grant a land entry trigger",
            &[CardType::Enchantment],
            "{1}",
            vec![continuous(
                StaticScope::all(CardPredicate::creature()),
                vec![Modification::GrantTriggered(Box::new(trigger))],
            )],
        ),
    );
    enter_and_settle(&mut s, "Forest");
    let used = s.game().state.turn.ability_uses_this_turn.clone();
    assert_eq!(used.len(), 2);
    let mut keys = used.keys();
    let (first, second) = (keys.next().unwrap(), keys.next().unwrap());
    assert_ne!(first.source, second.source);
    assert_eq!(first.set, second.set);
    assert!(matches!(first.set, AbilitySet::Acquired(_)));
    assert_eq!(
        recipients.map(|id| observed(&s, id).once_each_turn_used),
        [1, 1]
    );
    assert_eq!(recipients.map(|id| counters(&s, id)), [1, 1]);

    enter_and_settle(&mut s, "Forest");
    assert_eq!(recipients.map(|id| counters(&s, id)), [1, 1]);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        recipients.map(|id| observed(&s, id).once_each_turn_used),
        [0, 0]
    );
    enter_and_settle(&mut s, "Forest");
    assert_eq!(recipients.map(|id| counters(&s, id)), [2, 2]);
}

#[test]
fn composed_count_condition_waits_for_another_effect_in_the_type_layer() {
    use managym::state::{
        ability::Condition,
        card::{CardType, StaticAbility, StaticScope},
        predicate::CardPredicate,
    };

    let (mut s, _) = ogre_scenario();
    let condition = Condition::at_least(
        ObjectSelector::each_you_control(CardPredicate::subtype("Forest")).count(),
        1,
    );
    let reader = layer_fixture(
        &mut s,
        "Gray Ogre",
        witness(
            "Conditional artifact",
            &[CardType::Enchantment],
            "{2}",
            vec![StaticAbility::continuous(
                StaticScope::This,
                Some(condition),
                vec![Modification::AddTypes(vec![CardType::Artifact])],
            )],
        ),
    );
    assert!(!s.game().characteristics(reader).types.is_artifact());

    let writer = layer_fixture(
        &mut s,
        "Mountain",
        witness(
            "Forest maker",
            &[CardType::Land],
            "{1}",
            vec![continuous(
                StaticScope::This,
                vec![Modification::AddSubtypes(vec!["Forest".into()])],
            )],
        ),
    );
    assert!(s.game().characteristics(reader).types.is_artifact());
    let object = card_of(&s, writer);
    move_card(&mut s, object, ZoneType::Graveyard);
    assert!(!s.game().characteristics(reader).types.is_artifact());
}

#[test]
fn cr_613_dependency_overrides_timestamps_and_continues_across_layers() {
    use managym::state::{
        ability::Condition,
        card::{
            CardType, CardTypes, PrintedCharacteristics, StaticAbility, StaticLandType, StaticScope,
        },
        predicate::CardPredicate,
    };
    for moon_first in [false, true] {
        let (mut s, _) = ogre_scenario();
        let moon = PrintedCharacteristics {
            name: "Moon witness".into(),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::SetsLandType(StaticLandType {
                predicate: CardPredicate::nonbasic_land(),
                subtype: "Mountain".into(),
                condition: Some(Condition::Always),
            })],
            ..Default::default()
        };
        let urborg = PrintedCharacteristics {
            name: "Urborg witness".into(),
            types: CardTypes::new([CardType::Land]),
            statics: vec![continuous(
                StaticScope::all(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Modification::AddSubtypes(vec!["Swamp".into()])],
            )],
            ..Default::default()
        };
        let (moon_id, urborg_id) = if moon_first {
            let m = layer_fixture(&mut s, "Gray Ogre", moon);
            let u = layer_fixture(&mut s, "Mountain", urborg);
            (m, u)
        } else {
            let u = layer_fixture(&mut s, "Mountain", urborg);
            let m = layer_fixture(&mut s, "Gray Ogre", moon);
            (m, u)
        };
        assert!(s.game().characteristics(urborg_id).has_subtype("Mountain"));
        assert!(!s.game().characteristics(urborg_id).has_subtype("Swamp"));
        // Ability removal in layer 6 cannot erase the layer-4 Moon effect.
        indefinitely(&mut s, moon_id, Modification::LoseAllAbilities);
        assert!(s.game().characteristics(urborg_id).has_subtype("Mountain"));
        let object = card_of(&s, moon_id);
        move_card(&mut s, object, ZoneType::Graveyard);
        assert!(s.game().characteristics(urborg_id).has_subtype("Swamp"));
    }
    // Lattice/March: March depends on Lattice, even with the older timestamp.
    for lattice_first in [false, true] {
        let (mut s, _) = ogre_scenario();
        let lattice = PrintedCharacteristics {
            name: "Lattice witness".into(),
            types: CardTypes::new([CardType::Artifact]),
            mana_cost: Some(managym::state::mana::ManaCost::parse("{6}")),
            statics: vec![continuous(
                StaticScope::all(CardPredicate::default()),
                vec![Modification::AddTypes(vec![CardType::Artifact])],
            )],
            ..Default::default()
        };
        let march = PrintedCharacteristics {
            name: "March witness".into(),
            types: CardTypes::new([CardType::Enchantment]),
            mana_cost: Some(managym::state::mana::ManaCost::parse("{3}{U}")),
            statics: vec![continuous(
                StaticScope::all(
                    CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::creature()),
                ),
                vec![
                    Modification::BecomeCreature,
                    Modification::SetBasePt {
                        power: Some(
                            ObjectSelector::Affected
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        ),
                        toughness: Some(
                            ObjectSelector::Affected
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        ),
                    },
                ],
            )],
            ..Default::default()
        };
        let (l, m) = if lattice_first {
            let l = layer_fixture(&mut s, "Gray Ogre", lattice);
            let m = layer_fixture(&mut s, "Gray Ogre", march);
            (l, m)
        } else {
            let m = layer_fixture(&mut s, "Gray Ogre", march);
            let l = layer_fixture(&mut s, "Gray Ogre", lattice);
            (l, m)
        };
        assert_eq!(s.game().characteristics(l).pt(), (6, 6));
        assert_eq!(s.game().characteristics(m).pt(), (4, 4));
        let land = s.force_permanent_on_battlefield(0, "Mountain");
        assert!(s.game().characteristics(land).is_creature());
        assert_eq!(s.game().characteristics(land).pt(), (0, 0));
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        assert!(s.game().state.permanents[land].is_none());
    }
}

fn witness(
    name: &str,
    types: &[managym::state::card::CardType],
    cost: &str,
    statics: Vec<managym::state::card::StaticAbility>,
) -> managym::state::card::PrintedCharacteristics {
    managym::state::card::PrintedCharacteristics {
        name: name.into(),
        types: managym::state::card::CardTypes::new(types.iter().copied()),
        mana_cost: Some(managym::state::mana::ManaCost::parse(cost)),
        statics,
        ..Default::default()
    }
}

#[test]
fn graveyard_count_reads_each_cards_mana_value_cda_power_and_arrival() {
    use managym::state::{
        card::{CardType, StaticScope},
        predicate::CardPredicate,
    };
    let mut s = Scenario::new(
        deck(&[
            ("Mountain", 12),
            ("Gray Ogre", 8),
            ("Runeclaw Bear", 8),
            ("Dragonfly Swarm", 4),
            ("Lightning Bolt", 8),
        ]),
        deck(&[("Plains", 40)]),
        613_543,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let filter = CardPredicate {
        any_of: vec![CardPredicate {
            min_mana_value: Some(3),
            min_power: Some(2),
            from_battlefield_this_turn: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    let counter = layer_fixture(
        &mut s,
        "Gray Ogre",
        witness(
            "Graveyard witness",
            &[CardType::Creature],
            "{3}",
            vec![continuous(
                StaticScope::This,
                vec![Modification::SetBasePt {
                    power: Some(ObjectSelector::graveyard(Actor::You, filter).count()),
                    toughness: Some(EffectValue::Fixed(1)),
                }],
            )],
        ),
    );
    move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    for name in ["Runeclaw Bear", "Dragonfly Swarm"] {
        let permanent = s.force_permanent_on_battlefield(0, name);
        let object = card_of(&s, permanent);
        move_card(&mut s, object, ZoneType::Graveyard);
    }
    move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(counter).power, 0);
    // Only the Swarm now has sufficient power, mana value and a battlefield departure.
    move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(counter).power, 1);
}

#[test]
fn cr_613_humility_opalescence_and_dress_down_cda_timestamp_orders() {
    use managym::state::card::{CardType, StaticScope};
    use managym::state::predicate::CardPredicate;
    for humility_first in [false, true] {
        let (mut s, _) = ogre_scenario();
        let humility = witness(
            "Humility",
            &[CardType::Enchantment],
            "{2}{W}{W}",
            vec![continuous(
                StaticScope::all(CardPredicate::creature()),
                vec![
                    Modification::LoseAllAbilities,
                    Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(1)),
                        toughness: Some(EffectValue::Fixed(1)),
                    },
                ],
            )],
        );
        let opalescence = witness(
            "Opalescence",
            &[CardType::Enchantment],
            "{2}{W}{W}",
            vec![continuous(
                StaticScope::other(CardPredicate {
                    card_type: Some(CardType::Enchantment),
                    ..Default::default()
                }),
                vec![
                    Modification::BecomeCreature,
                    Modification::SetBasePt {
                        power: Some(
                            ObjectSelector::Affected
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        ),
                        toughness: Some(
                            ObjectSelector::Affected
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        ),
                    },
                ],
            )],
        );
        let (h, o) = if humility_first {
            let h = layer_fixture(&mut s, "Gray Ogre", humility);
            let o = layer_fixture(&mut s, "Gray Ogre", opalescence);
            (h, o)
        } else {
            let o = layer_fixture(&mut s, "Gray Ogre", opalescence);
            let h = layer_fixture(&mut s, "Gray Ogre", humility);
            (h, o)
        };
        let h_view = s.game().characteristics(h);
        assert!(h_view.abilities_lost);
        assert_eq!(h_view.pt(), if humility_first { (4, 4) } else { (1, 1) });
        assert!(!s.game().characteristics(o).is_creature());
    }
    let (mut s, _) = ogre_scenario();
    let mut goyf = witness(
        "Tarmogoyf",
        &[CardType::Creature],
        "{1}{G}",
        vec![managym::state::card::StaticAbility::Continuous(
            managym::state::card::StaticContinuous {
                scope: StaticScope::This,
                condition: None,
                characteristic_defining: true,
                modifications: vec![Modification::SetBasePt {
                    power: Some(
                        ObjectSelector::graveyard(Actor::AnyPlayer, CardPredicate::default())
                            .property(ObjectProperty::CardTypes, Aggregate::Distinct),
                    ),
                    toughness: Some(
                        ObjectSelector::graveyard(Actor::AnyPlayer, CardPredicate::default())
                            .property(ObjectProperty::CardTypes, Aggregate::Distinct)
                            .plus(1),
                    ),
                }],
            },
        )],
    );
    goyf.toughness = Some(1);
    let g = layer_fixture(&mut s, "Gray Ogre", goyf);
    let object = crate::support::inspect::library_card(&s, 0, "Mountain");
    move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(g).pt(), (1, 2));
    let dress = layer_fixture(
        &mut s,
        "Gray Ogre",
        witness(
            "Dress Down",
            &[CardType::Enchantment],
            "{1}{U}",
            vec![continuous(
                StaticScope::all(CardPredicate::creature()),
                vec![Modification::LoseAllAbilities],
            )],
        ),
    );
    assert_eq!(s.game().characteristics(g).pt(), (0, 1));
    let object = card_of(&s, dress);
    move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(g).pt(), (2, 3));
}

#[test]
fn cr_613_ygra_imprisoned_retains_food_grants_and_painter_retains_color() {
    use managym::state::{
        ability::{Effect, PaymentCost},
        card::{ActivatedAbilityDefinition, CardType, StaticAbility, StaticScope},
        mana::{Color, ManaCost},
        payment::How,
        predicate::CardPredicate,
    };
    for aura_first in [false, true] {
        let (mut s, ogre) = ogre_scenario();
        let food = ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{2}"),
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
            ],
            effects: vec![Effect::gain_life(3)],
            ..Default::default()
        };
        let ygra = witness(
            "Ygra",
            &[CardType::Creature],
            "{3}{B}{G}",
            vec![
                StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}"))),
                continuous(
                    StaticScope::other(CardPredicate::creature()),
                    vec![
                        Modification::AddTypes(vec![CardType::Artifact]),
                        Modification::AddSubtypes(vec!["Food".into()]),
                        Modification::GrantActivated(Box::new(food)),
                    ],
                ),
            ],
        );
        let mut aura = witness(
            "Imprisoned",
            &[CardType::Enchantment],
            "{2}{U}",
            vec![continuous(
                StaticScope::Attached,
                vec![
                    Modification::SetTypes {
                        types: vec![CardType::Land],
                        subtypes: vec![],
                    },
                    Modification::LoseAllAbilities,
                    Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                        costs: vec![PaymentCost::source(How::Tapped)],
                        effects: vec![Effect::add_mana(managym::state::mana::Mana::parse("C"))],
                        ..Default::default()
                    })),
                ],
            )],
        );
        aura.subtypes = vec!["Aura".into()];
        let (y, a) = if aura_first {
            let a = layer_fixture(&mut s, "Gray Ogre", aura);
            let y = layer_fixture(&mut s, "Gray Ogre", ygra);
            (y, a)
        } else {
            let y = layer_fixture(&mut s, "Gray Ogre", ygra);
            let a = layer_fixture(&mut s, "Gray Ogre", aura);
            (y, a)
        };
        s.game_mut().state.permanents[a]
            .as_mut()
            .unwrap()
            .attached_to = s
            .game()
            .permanent_object(y)
            .map(managym::state::game_object::AttachmentTarget::Permanent);
        let view = s.game().characteristics(y);
        assert!(view.is_land() && !view.is_creature() && view.ward.is_none());
        assert_eq!(view.activated_abilities.len(), 1);
        let other = s.game().characteristics(ogre);
        assert!(other.has_subtype("Food") && other.types.is_artifact());
        assert_eq!(other.activated_abilities.len(), 1);
        assert!(other.activated_abilities[0].sacrifices_source());
    }
    let (mut s, ogre) = ogre_scenario();
    let mut painter = witness(
        "Painter",
        &[CardType::Creature],
        "{2}",
        vec![continuous(
            StaticScope::all(CardPredicate::default()),
            vec![Modification::AddColors([Color::Blue].into_iter().collect())],
        )],
    );
    painter.power = Some(1);
    painter.toughness = Some(3);
    let p = layer_fixture(&mut s, "Gray Ogre", painter);
    indefinitely(&mut s, p, Modification::LoseAllAbilities);
    assert!(s.game().characteristics(ogre).colors.contains(&Color::Blue));
    let object = card_of(&s, p);
    move_card(&mut s, object, ZoneType::Graveyard);
    assert!(!s.game().characteristics(ogre).colors.contains(&Color::Blue));
    // Modifiers and counters precede the layer-7d switch.
    indefinitely(
        &mut s,
        ogre,
        Modification::SetBasePt {
            power: Some(1),
            toughness: Some(4),
        },
    );
    indefinitely(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: 2,
            toughness: 0,
        },
    );
    indefinitely(&mut s, ogre, Modification::SwitchPt);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 3));
}

#[test]
fn cr_613_sun_urborg_magus_and_saga_keep_earlier_layers_and_external_grants() {
    use managym::state::{
        ability::{Ability, Condition, Effect, TriggerCondition},
        card::{ActivatedAbilityDefinition, CardType, StaticAbility, StaticLandType, StaticScope},
        mana::Mana,
        predicate::CardPredicate,
    };
    for sun_first in [false, true] {
        let (mut s, _) = ogre_scenario();
        let urborg = witness(
            "Urborg",
            &[CardType::Land],
            "{0}",
            vec![continuous(
                StaticScope::all(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Modification::AddSubtypes(vec!["Swamp".into()])],
            )],
        );
        let sun = witness(
            "Sun",
            &[CardType::Enchantment],
            "{2}{R}",
            vec![continuous(
                StaticScope::all(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Modification::LoseNonManaAbilities],
            )],
        );
        let u = if sun_first {
            layer_fixture(&mut s, "Gray Ogre", sun);
            layer_fixture(&mut s, "Mountain", urborg)
        } else {
            let u = layer_fixture(&mut s, "Mountain", urborg);
            layer_fixture(&mut s, "Gray Ogre", sun);
            u
        };
        assert!(s.game().characteristics(u).has_subtype("Swamp"));
        assert_eq!(s.game().characteristics(u).activated_abilities.len(), 1);
    }
    let (mut s, _) = ogre_scenario();
    let mut moon = witness(
        "Magus",
        &[CardType::Creature],
        "{2}{R}",
        vec![StaticAbility::SetsLandType(StaticLandType {
            predicate: CardPredicate::nonbasic_land(),
            subtype: "Mountain".into(),
            condition: Some(Condition::Always),
        })],
    );
    moon.power = Some(2);
    moon.toughness = Some(2);
    let m = layer_fixture(&mut s, "Gray Ogre", moon);
    let mut saga = witness(
        "Saga",
        &[CardType::Land, CardType::Enchantment],
        "{0}",
        vec![],
    );
    saga.subtypes = vec!["Saga".into()];
    saga.abilities = vec![Ability::Triggered {
        condition: TriggerCondition::Chapter { chapter: 3 },
        intervening_if: None,
        program: vec![Effect::draw_cards(
            managym::state::ability::EffectValue::Fixed(1),
        )]
        .into(),
    }];
    let u = layer_fixture(&mut s, "Mountain", saga);
    indefinitely(&mut s, m, Modification::LoseAllAbilities);
    assert!(s.game().characteristics(u).has_subtype("Mountain"));
    assert!(s.game().characteristics(u).triggered_abilities.is_empty());
    indefinitely(
        &mut s,
        u,
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::add_mana(Mana::parse("C"))],
            ..Default::default()
        })),
    );
    indefinitely(
        &mut s,
        u,
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            mana_cost: managym::state::mana::ManaCost::parse("{2}"),
            costs: vec![PaymentCost::source(How::Tapped)],
            // Existing Construct token witnesses the retained creation program;
            // Saga-specific token sizing is independent of this layer interaction.
            effects: vec![Effect::create_tokens("token.ballistic_boulder", 1)],
            ..Default::default()
        })),
    );
    assert_eq!(s.game().characteristics(u).activated_abilities.len(), 3);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(
        s.game().state.permanents[u]
            .as_ref()
            .unwrap()
            .counter_count(managym::state::permanent::CounterKind::Lore),
        0
    );
}

#[test]
fn cr_613_dress_down_enters_animated_without_draw_or_end_step_trigger() {
    use managym::state::{
        ability::{
            Ability, Actor, Effect, EffectValue, TriggerCondition, TriggerSubject, TurnStep,
        },
        card::{CardType, StaticScope},
        predicate::CardPredicate,
    };
    let (mut s, _) = ogre_scenario();
    layer_fixture(
        &mut s,
        "Gray Ogre",
        witness(
            "Opalescence",
            &[CardType::Enchantment],
            "{2}{W}{W}",
            vec![continuous(
                StaticScope::other(CardPredicate {
                    card_type: Some(CardType::Enchantment),
                    ..Default::default()
                }),
                vec![
                    Modification::BecomeCreature,
                    Modification::SetBasePt {
                        power: Some(
                            ObjectSelector::Affected
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        ),
                        toughness: Some(
                            ObjectSelector::Affected
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        ),
                    },
                ],
            )],
        ),
    );
    let mut dress = witness(
        "Dress Down",
        &[CardType::Enchantment],
        "{1}{U}",
        vec![continuous(
            StaticScope::all(CardPredicate::creature()),
            vec![Modification::LoseAllAbilities],
        )],
    );
    dress.abilities = vec![
        Ability::Triggered {
            condition: TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::This,
                per: managym::state::ability::Per::Object,
            },
            intervening_if: None,
            program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
        },
        Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: None,
            program: vec![Effect::sacrifice_this()].into(),
        },
    ];
    let d = layer_fixture(&mut s, "Gray Ogre", dress);
    let object = card_of(&s, d);
    let object = move_card(&mut s, object, ZoneType::Hand);
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::settle(&mut s);
    let id = permanent_of(&s, object).unwrap();
    assert_eq!(s.game().characteristics(id).pt(), (2, 2));
    assert!(s.game().characteristics(id).triggered_abilities.is_empty());
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand - 1
    );
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
}

#[test]
fn cr_613_tap_condition_invalidates_cache_and_dependency_loop_uses_timestamps() {
    use managym::state::{
        ability::{Condition, Effect},
        card::{
            ActivatedAbilityDefinition, CardType, StaticAbility, StaticContinuous, StaticScope,
        },
        mana::Mana,
        predicate::CardPredicate,
    };
    let (mut s, ogre) = ogre_scenario();
    s.allow_priority_floats();
    let mut definition = witness(
        "Tap witness",
        &[CardType::Artifact],
        "{1}",
        vec![StaticAbility::Continuous(StaticContinuous {
            scope: StaticScope::all(CardPredicate::creature()),
            condition: Some(Condition::SourceTapped),
            characteristic_defining: false,
            modifications: vec![Modification::ModifyPt {
                power: EffectValue::Fixed(2),
                toughness: EffectValue::Fixed(2),
            }],
        })],
    );
    definition.activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::add_mana(Mana::parse("C"))],
        ..Default::default()
    }];
    let source = layer_fixture(&mut s, "Gray Ogre", definition);
    let before = s.game().characteristics(ogre);
    assert_eq!(before.pt(), (2, 2));
    crate::support::play::activate(&mut s, source, 0);
    crate::support::play::settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(before.pt(), (2, 2));
    for blue_first in [false, true] {
        let (mut s, ogre) = ogre_scenario();
        s.allow_priority_floats();
        let to_artifact = witness(
            "Artifact loop",
            &[CardType::Enchantment],
            "{1}",
            vec![continuous(
                StaticScope::all(CardPredicate {
                    card_type: Some(CardType::Enchantment),
                    ..Default::default()
                }),
                vec![Modification::AddTypes(vec![CardType::Artifact])],
            )],
        );
        let to_enchantment = witness(
            "Enchantment loop",
            &[CardType::Artifact],
            "{1}",
            vec![continuous(
                StaticScope::all(CardPredicate {
                    card_type: Some(CardType::Artifact),
                    ..Default::default()
                }),
                vec![Modification::AddTypes(vec![CardType::Enchantment])],
            )],
        );
        let (a, b) = if blue_first {
            let a = layer_fixture(&mut s, "Gray Ogre", to_artifact);
            let b = layer_fixture(&mut s, "Gray Ogre", to_enchantment);
            (a, b)
        } else {
            let b = layer_fixture(&mut s, "Gray Ogre", to_enchantment);
            let a = layer_fixture(&mut s, "Gray Ogre", to_artifact);
            (a, b)
        };
        for id in [a, b] {
            let view = s.game().characteristics(id);
            assert!(view.types.is_artifact() && view.types.is_enchantment());
        }
        assert!(!s.game().characteristics(ogre).types.is_artifact());
    }
}

#[test]
fn cr_613_dependency_loop_keeps_timestamp_order_and_copy_ignores_grants_and_loss() {
    use managym::state::{
        ability::Effect,
        card::{ActivatedAbilityDefinition, CardType, StaticScope},
        predicate::CardPredicate,
    };
    for reverse in [false, true] {
        let (mut s, _) = ogre_scenario();
        let make = |name| {
            let mut d = witness(
                name,
                &[CardType::Creature],
                "{2}",
                vec![continuous(
                    StaticScope::other(CardPredicate::creature()),
                    vec![Modification::LoseAllAbilities],
                )],
            );
            d.power = Some(2);
            d.toughness = Some(2);
            d
        };
        let early = layer_fixture(&mut s, "Gray Ogre", make(if reverse { "B" } else { "A" }));
        let late = layer_fixture(&mut s, "Gray Ogre", make(if reverse { "A" } else { "B" }));
        assert!(!s.game().characteristics(early).abilities_lost);
        assert!(s.game().characteristics(late).abilities_lost);
    }
    let (mut s, source) = ogre_scenario();
    let object = card_of(&s, source);
    s.game_mut().state[object].keywords = Keywords::of(&[Keyword::Flying]);
    indefinitely(&mut s, source, Modification::LoseAllAbilities);
    indefinitely(
        &mut s,
        source,
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            effects: vec![Effect::CreateTokenCopy {
                count: 1.into(),
                of: managym::state::ability::ObjectSelector::This,
                exceptions: vec![],
                tapped: false,
                tapped_and_attacking: false,
            }],
            ..Default::default()
        })),
    );
    assert!(!s
        .game()
        .characteristics(source)
        .keywords
        .has(Keyword::Flying));
    crate::support::play::activate(&mut s, source, 0);
    crate::support::play::settle(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .find(|&id| s.game().state[card_of(&s, id)].kind() == ObjectKind::Token)
        .unwrap();
    let view = s.game().characteristics(copy);
    assert!(view.keywords.has(Keyword::Flying));
    assert!(!view.abilities_lost && view.activated_abilities.is_empty());
}

#[test]
fn cr_613_moon_after_saga_chapters_preserves_their_resolved_abilities() {
    use managym::state::{
        ability::{Ability, Condition, Effect, ObjectSelector, TriggerCondition},
        card::{ActivatedAbilityDefinition, CardType, StaticAbility, StaticLandType},
        mana::{Mana, ManaCost},
        permanent::CounterKind,
        predicate::CardPredicate,
    };
    let (mut s, _) = ogre_scenario();
    let grants = [
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::add_mana(Mana::parse("C"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            mana_cost: ManaCost::parse("{2}"),
            // Existing Construct token witnesses the retained creation program;
            // Saga-specific token sizing is independent of this layer interaction.
            effects: vec![Effect::create_tokens("token.ballistic_boulder", 1)],
            ..Default::default()
        },
    ];
    let mut saga = witness(
        "Saga",
        &[CardType::Land, CardType::Enchantment],
        "{0}",
        vec![],
    );
    saga.subtypes = vec!["Saga".into()];
    saga.abilities = grants
        .into_iter()
        .enumerate()
        .map(|(i, grant)| Ability::Triggered {
            condition: TriggerCondition::Chapter {
                chapter: (i + 1) as u8,
            },
            intervening_if: None,
            program: vec![Effect::indefinitely(
                ObjectSelector::This,
                Modification::GrantActivated(Box::new(grant)),
            )]
            .into(),
        })
        .collect();
    saga.abilities.push(Ability::Triggered {
        condition: TriggerCondition::Chapter { chapter: 3 },
        intervening_if: None,
        program: vec![Effect::draw_cards(
            managym::state::ability::EffectValue::Fixed(1),
        )]
        .into(),
    });
    let old = layer_fixture(&mut s, "Mountain", saga);
    let object = card_of(&s, old);
    let object = move_card(&mut s, object, ZoneType::Hand);
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    crate::support::play::settle(&mut s);
    let saga = permanent_of(&s, object).unwrap();
    assert_eq!(
        s.game().state.permanents[saga]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Lore),
        1
    );
    assert_eq!(s.game().characteristics(saga).activated_abilities.len(), 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.pass_priority();
    crate::support::play::settle(&mut s);
    assert_eq!(s.game().characteristics(saga).activated_abilities.len(), 2);
    let moon = witness(
        "Moon",
        &[CardType::Enchantment],
        "{2}{R}",
        vec![StaticAbility::SetsLandType(StaticLandType {
            predicate: CardPredicate::nonbasic_land(),
            subtype: "Mountain".into(),
            condition: Some(Condition::Always),
        })],
    );
    layer_fixture(&mut s, "Gray Ogre", moon);
    assert_eq!(s.game().characteristics(saga).activated_abilities.len(), 3);
    s.set_player_mana_pool(0, "2");
    // Mountain's intrinsic mana is index 0, then chapter I and chapter II.
    crate::support::play::activate(&mut s, saga, 2);
    crate::support::play::settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Ballistic Boulder").len(),
        1
    );
    assert!(s
        .game()
        .characteristics(saga)
        .triggered_abilities
        .is_empty());
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(
        s.game().state.permanents[saga]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Lore),
        2
    );
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
}

#[test]
fn cr_613_granted_activation_retains_program_after_sacrificing_source_and_suspending() {
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_rows::InputRows,
        },
        state::{
            ability::{Effect, PaymentCost},
            card::ActivatedAbilityDefinition,
            mana::ManaCost,
            payment::How,
        },
    };
    let (mut s, source) = ogre_scenario();
    indefinitely(
        &mut s,
        source,
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Sacrificed)],
            mana_cost: ManaCost::parse("{2}"),
            cost_modifications: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
            )],
            effects: vec![Effect::discard_draw(1, 1)],
            ..Default::default()
        })),
    );
    let object = s.game().permanent_object(source).unwrap();
    crate::support::play::activate(&mut s, source, 0);
    assert!(s.game().state.permanents[source].is_none());
    let lki = s.game().object_lki(object).unwrap();
    assert!(
        !lki.battlefield.has_no_abilities,
        "the Ogre had the granted activation when it was sacrificed"
    );
    let config = ObservationEncoderConfig::default();
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let stacked = obs
        .continuation
        .iter()
        .find(|frame| frame.kind == 2)
        .unwrap();
    assert!(!stacked.program.is_empty());
    assert!(stacked.program_description.is_some());
    assert!(obs.shared_effects.as_ref().unwrap().is_empty());
    assert!(InputRows::read(&obs, &config).is_ok());
    for _ in 0..4 {
        if s.game().state.suspended_decision.is_some() {
            break;
        }
        s.pass_priority();
    }
    assert!(s.game().state.suspended_decision.is_some());
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let resolution = obs
        .continuation
        .iter()
        .find(|frame| frame.kind == 5 && !frame.program.is_empty())
        .unwrap();
    assert_eq!(resolution.program, stacked.program);
    assert_eq!(resolution.program_description, stacked.program_description);
    let opponent = Observation::for_player(s.game(), PlayerId(1));
    let public = opponent.continuation.iter().find(|f| f.kind == 2).unwrap();
    assert_eq!(public.program, stacked.program);
    assert_eq!(public.program_description, stacked.program_description);
    assert!(opponent.continuation.iter().all(|f| f.kind != 5));
    let fork = s.game().clone();
    assert_eq!(
        InputRows::read(&obs, &config).unwrap(),
        InputRows::read(&Observation::for_player(&fork, PlayerId(0)), &config).unwrap()
    );
    crate::support::play::settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn cr_613_source_relative_alternatives_agree_in_layers_and_rule_restrictions() {
    use managym::state::{
        card::{CardType, Restriction, StaticAbility, StaticRestriction, StaticScope},
        predicate::CardPredicate,
    };
    let (mut s, ogre) = ogre_scenario();
    let scope = StaticScope::all(CardPredicate {
        any_of: vec![CardPredicate::namesake()],
        ..Default::default()
    });
    layer_fixture(
        &mut s,
        "Gray Ogre",
        witness(
            "Gray Ogre",
            &[CardType::Enchantment],
            "{2}",
            vec![
                continuous(
                    scope.clone(),
                    vec![Modification::ModifyPt {
                        power: EffectValue::Fixed(2),
                        toughness: EffectValue::Fixed(2),
                    }],
                ),
                StaticAbility::Restriction(StaticRestriction {
                    scope,
                    kind: Restriction::DoesntUntap,
                    unless: None,
                }),
            ],
        ),
    );
    // Both the layer computation and the later rule question must keep the
    // source name while descending into the alternative predicate.
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.game().state.permanents[ogre].as_ref().unwrap().tapped);
    assert!(!s.game().state.permanents[land].as_ref().unwrap().tapped);
}

#[test]
fn cr_613_power_modifiers_count_namesakes_of_each_source() {
    use managym::state::{
        card::{CardType, StaticScope},
        predicate::CardPredicate,
    };

    let (mut s, _) = ogre_scenario();
    let mut namesake_counter = |name| {
        let count = ObjectSelector::each_you_control(CardPredicate {
            any_of: vec![CardPredicate::namesake()],
            ..Default::default()
        })
        .count();
        let modifier = continuous(
            StaticScope::This,
            vec![Modification::ModifyPt {
                power: count.clone(),
                toughness: count,
            }],
        );
        layer_fixture(
            &mut s,
            "Gray Ogre",
            witness(name, &[CardType::Creature], "{2}", vec![modifier]),
        )
    };
    let ogre = namesake_counter("Gray Ogre");
    let bear = namesake_counter("Runeclaw Bear");
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert_eq!(s.game().characteristics(bear).pt(), (1, 1));
}

#[test]
fn cr_613_keyword_predicate_dependency_overrides_grant_timestamp() {
    use managym::state::{
        card::{CardType, StaticScope},
        predicate::CardPredicate,
    };
    for flying_first in [true, false] {
        let (mut s, ogre) = ogre_scenario();
        let flying_grant = witness(
            "Flying grant",
            &[CardType::Enchantment],
            "{1}",
            vec![continuous(
                StaticScope::all(CardPredicate::creature()),
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))],
            )],
        );
        let trample_grant = witness(
            "Flying creatures trample",
            &[CardType::Enchantment],
            "{1}",
            vec![continuous(
                StaticScope::all(CardPredicate {
                    any_of: vec![CardPredicate {
                        keyword: Some(Keyword::Flying),
                        ..Default::default()
                    }],
                    ..CardPredicate::creature()
                }),
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Trample]))],
            )],
        );
        let grants = if flying_first {
            [flying_grant, trample_grant]
        } else {
            [trample_grant, flying_grant]
        };
        for grant in grants {
            layer_fixture(&mut s, "Gray Ogre", grant);
        }
        let view = s.game().characteristics(ogre);
        assert!(view.keywords.has(Keyword::Flying));
        assert!(view.keywords.has(Keyword::Trample));
    }
}

#[test]
fn cr_613_copiable_definition_changes_detach_warmed_forks() {
    use managym::state::card::StaticScope;

    let (s, ogre) = ogre_scenario();
    let object = card_of(&s, ogre);
    let root = s.game();
    let before = root.characteristics(ogre);
    let mut branch = root.clone();
    // Copy exceptions and transformed faces can change copiable values without
    // assigning a new catalog row. Keep the same slot, row and timestamp here.
    branch.state[object].power = Some(7);
    branch.state[object].statics.push(continuous(
        StaticScope::This,
        vec![Modification::ModifyPt {
            power: EffectValue::Fixed(2),
            toughness: EffectValue::Fixed(3),
        }],
    ));
    assert_eq!(branch.characteristics(ogre).pt(), (9, 5));
    assert_eq!(root.characteristics(ogre), before);
    assert_eq!(before.pt(), (2, 2));

    let mut sibling = branch.clone();
    sibling.state[object].statics.clear();
    assert_eq!(sibling.characteristics(ogre).pt(), (7, 2));
    assert_eq!(branch.characteristics(ogre).pt(), (9, 5));
    assert_eq!(root.characteristics(ogre).pt(), (2, 2));
}

/// A static ability's modification outside the layer system (a prohibition or
/// prevention) has no reader in CR 613 evaluation. Debug builds refuse it where
/// the definition is first evaluated rather than letting the card do nothing.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "has no layer")]
fn cr_613_continuous_static_without_a_layer_is_refused() {
    use managym::state::card::{Restriction, StaticScope};

    let (s, ogre) = ogre_scenario();
    let object = card_of(&s, ogre);
    let mut game = s.game().clone();
    game.state[object].statics.push(continuous(
        StaticScope::This,
        vec![Modification::Restriction(Restriction::CantBlock)],
    ));
    game.characteristics(ogre);
}

fn animate_as_one_one(s: &mut Scenario, card_type: managym::state::card::CardType, name: &str) {
    use managym::state::{
        card::{CardType, StaticScope},
        predicate::CardPredicate,
    };
    let animation = continuous(
        StaticScope::all(CardPredicate::card_type(card_type)),
        vec![
            Modification::BecomeCreature,
            Modification::SetBasePt {
                power: Some(1.into()),
                toughness: Some(1.into()),
            },
        ],
    );
    layer_fixture(
        s,
        "Gray Ogre",
        witness(name, &[CardType::Enchantment], "{3}", vec![animation]),
    );
}

#[test]
fn cr_205_1b_205_4b_land_animation_preserves_other_types_and_supertypes() {
    use managym::state::card::CardType;

    let (mut s, _) = ogre_scenario();
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    let artifact_land = layer_fixture(
        &mut s,
        "Mountain",
        witness(
            "Artifact Land",
            &[CardType::Artifact, CardType::Land],
            "{0}",
            vec![],
        ),
    );
    let mut legendary = witness("Legendary Land", &[CardType::Land], "{0}", vec![]);
    legendary.supertypes.push("Legendary".into());
    let legendary = layer_fixture(&mut s, "Mountain", legendary);
    animate_as_one_one(&mut s, CardType::Land, "Animate Lands");
    for land in [mountain, artifact_land, legendary] {
        let view = s.game().characteristics(land);
        assert!(view.is_land() && view.is_creature());
        assert_eq!(view.pt(), (1, 1));
    }
    let basic = s.game().characteristics(mountain);
    assert!(
        basic.has_subtype("Mountain")
            && s.game().state[card_of(&s, mountain)]
                .supertypes
                .iter()
                .any(|t| t == "basic")
    );
    assert!(s.game().characteristics(artifact_land).types.is_artifact());
    assert!(s.game().characteristics(legendary).is_legendary);
}

#[test]
fn cr_205_1b_artifact_animation_preserves_enchantment_type() {
    use managym::state::card::CardType;

    let (mut s, _) = ogre_scenario();
    let subject = layer_fixture(
        &mut s,
        "Gray Ogre",
        witness(
            "Artifact Enchantment",
            &[CardType::Artifact, CardType::Enchantment],
            "{2}",
            vec![],
        ),
    );
    animate_as_one_one(&mut s, CardType::Artifact, "Animate Artifacts");
    let view = s.game().characteristics(subject);
    assert!(view.types.is_artifact() && view.types.is_enchantment() && view.is_creature());
    assert_eq!(view.pt(), (1, 1));
}

fn white_creatures() -> managym::state::predicate::CardPredicate {
    use managym::state::{mana::Color, predicate::CardPredicate};
    CardPredicate {
        colors_any: vec![Color::White],
        ..CardPredicate::creature()
    }
}

fn white_anthem(s: &mut Scenario) {
    use managym::state::card::{CardType, StaticScope};
    layer_fixture(
        s,
        "Sol Ring",
        witness(
            "White Anthem",
            &[CardType::Enchantment],
            "{1}{W}",
            vec![continuous(
                StaticScope::all(white_creatures()),
                vec![Modification::pump(1, 1)],
            )],
        ),
    );
}

#[test]
fn cr_611_2c_resolved_boost_keeps_the_original_white_creatures() {
    use crate::support::play::{cast_card, resolve_top, spend_colorless};
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        mana::Color,
    };

    let mut s = five_color_setup(&[
        "Gray Ogre",
        "Day of Judgment",
        "Llanowar Elves",
        "Savannah Lions",
    ]);
    let original = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let red = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        original,
        Modification::SetColors([Color::White].into()),
    );
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::ApplyContinuous {
        affected: ObjectSelector::each(ObjectClause::permanent(white_creatures())),
        modification: Modification::pump(1, 1),
        duration: EffectDuration::EndOfTurn,
    }]
    .into();
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);

    until_end_of_turn(
        &mut s,
        original,
        Modification::SetColors([Color::Blue].into()),
    );
    until_end_of_turn(&mut s, red, Modification::SetColors([Color::White].into()));
    let newcomer = s.force_permanent_on_battlefield(0, "Savannah Lions");
    assert_eq!(s.game().characteristics(original).pt(), (2, 2));
    assert_eq!(s.game().characteristics(red).pt(), (2, 2));
    assert_eq!(s.game().characteristics(newcomer).pt(), (2, 1));
}

#[test]
fn cr_611_3b_static_boost_tracks_creature_color() {
    use managym::state::mana::Color;
    let mut s = five_color_setup(&["Sol Ring", "Llanowar Elves"]);
    let creature = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    white_anthem(&mut s);
    assert_eq!(s.game().characteristics(creature).pt(), (1, 1));
    indefinitely(
        &mut s,
        creature,
        Modification::SetColors([Color::White].into()),
    );
    assert_eq!(s.game().characteristics(creature).pt(), (2, 2));
    indefinitely(
        &mut s,
        creature,
        Modification::SetColors([Color::Blue].into()),
    );
    assert_eq!(s.game().characteristics(creature).pt(), (1, 1));
}

#[test]
fn cr_611_3c_entry_triggers_see_the_static_boost_immediately() {
    use crate::support::play::{cast_card, resolve_top, settle};
    use managym::state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        predicate::CardPredicate,
    };
    let mut s = five_color_setup(&["Sol Ring", "Healer's Hawk"]);
    white_anthem(&mut s);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    let watcher = card_of(&s, watcher);
    for (min_power, max_power, life) in [(0, 1, 10), (2, 2, 1)] {
        inject_ability(
            &mut s,
            watcher,
            Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::any(CardPredicate {
                        min_power: Some(min_power),
                        max_power: Some(max_power),
                        ..CardPredicate::creature()
                    }),
                    per: managym::state::ability::Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::gain_life(life)].into(),
            },
        );
    }
    let card = move_to_hand(&mut s, "Healer's Hawk");
    cast_card(&mut s, card);
    resolve_top(&mut s);
    assert_eq!(
        s.game()
            .characteristics(permanent_of(&s, card).unwrap())
            .pt(),
        (2, 2)
    );
    settle(&mut s);
    s.assert_life(0, 21);
}

fn switched_creature() -> (Scenario, PermanentId) {
    let (mut s, creature) = ogre_scenario();
    indefinitely(
        &mut s,
        creature,
        Modification::SetBasePt {
            power: Some(1),
            toughness: Some(3),
        },
    );
    until_end_of_turn(&mut s, creature, Modification::pump(0, 1));
    indefinitely(&mut s, creature, Modification::SwitchPt);
    assert_eq!(s.game().characteristics(creature).pt(), (4, 1));
    (s, creature)
}

#[test]
fn cr_613_4d_power_modifier_applies_before_switch() {
    let (mut s, creature) = switched_creature();
    until_end_of_turn(&mut s, creature, Modification::pump(5, 0));
    assert_eq!(s.game().characteristics(creature).pt(), (4, 6));
}

#[test]
fn cr_613_4d_expiring_toughness_modifier_changes_switched_power() {
    let (mut s, creature) = switched_creature();
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(creature).pt(), (3, 1));
}

#[test]
fn cr_613_4d_two_switches_restore_modified_stats() {
    let (mut s, creature) = switched_creature();
    indefinitely(&mut s, creature, Modification::SwitchPt);
    assert_eq!(s.game().characteristics(creature).pt(), (1, 4));
}

#[test]
fn cr_613_5_gray_ogre_combines_counters_and_stat_modifiers() {
    use managym::state::{
        card::{CardType, StaticScope},
        permanent::CounterKind,
        predicate::CardPredicate,
    };
    let (mut s, ogre) = ogre_scenario();
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    until_end_of_turn(&mut s, ogre, Modification::pump(4, 4));
    assert_eq!(s.game().characteristics(ogre).pt(), (7, 7));
    let boost = continuous(
        StaticScope::you_control(CardPredicate::creature()),
        vec![Modification::pump(0, 2)],
    );
    layer_fixture(
        &mut s,
        "Gray Ogre",
        witness(
            "Toughness Boost",
            &[CardType::Enchantment],
            "{3}",
            vec![boost],
        ),
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (7, 9));
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetBasePt {
            power: Some(0),
            toughness: Some(1),
        },
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 8));
}

#[test]
fn cr_613_6_color_and_power_parts_apply_in_their_layers() {
    use crate::support::play::{activate, resolve_top};
    use managym::state::{
        ability::{Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
        mana::Color,
    };
    for color in [Color::White, Color::Blue] {
        let mut s = five_color_setup(&["Sol Ring", "Gray Ogre"]);
        white_anthem(&mut s);
        let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = card_of(&s, creature);
        // Each branch supplies one possible color choice of the unnamed effect.
        s.game_mut().state[card]
            .activated_abilities
            .push(ActivatedAbilityDefinition {
                effects: [
                    Modification::pump(1, 1),
                    Modification::SetColors([color].into()),
                ]
                .map(|modification| Effect::ApplyContinuous {
                    affected: ObjectSelector::This,
                    modification,
                    duration: EffectDuration::EndOfTurn,
                })
                .into(),
                ..Default::default()
            });
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, creature, 0);
        resolve_top(&mut s);
        let view = s.game().characteristics(creature);
        assert_eq!(view.colors, [color].into());
        let expected = if color == Color::White { 4 } else { 3 };
        assert_eq!(view.pt(), (expected, expected));
        s.advance_to_active_step(1, StepKind::Upkeep);
        let view = s.game().characteristics(creature);
        assert_eq!(view.colors, [Color::Red].into());
        assert_eq!(view.pt(), (2, 2));
    }
}

#[test]
fn cr_613_6_base_stats_apply_to_the_artifacts_animated_in_layer_four() {
    use crate::support::play::{cast_card, resolve_top, spend_colorless};
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        card::CardType,
        predicate::CardPredicate,
    };
    let mut s = five_color_setup(&["Sol Ring", "Adaptive Automaton", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let creature = s.force_permanent_on_battlefield(0, "Adaptive Automaton");
    indefinitely(&mut s, creature, Modification::pump(1, 1));
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::Remember {
        what: ObjectSelector::each(ObjectClause::permanent(
            CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::creature()),
        )),
    }]
    .into();
    s.game_mut().state[spell]
        .spell_effects
        .effects_mut()
        .unwrap()
        .extend(
            [
                Modification::BecomeCreature,
                Modification::SetBasePt {
                    power: Some(2.into()),
                    toughness: Some(2.into()),
                },
            ]
            .map(|modification| Effect::ApplyContinuous {
                affected: ObjectSelector::Remembered,
                modification,
                duration: EffectDuration::EndOfTurn,
            }),
        );
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let animated = s.game().characteristics(artifact);
    assert!(animated.is_creature() && animated.types.is_artifact());
    assert_eq!(animated.pt(), (2, 2));
    assert_eq!(s.game().characteristics(creature).pt(), (3, 3));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!s.game().characteristics(artifact).is_creature());
}

fn layer_aura(
    s: &mut Scenario,
    target: PermanentId,
    title: &str,
    change: Modification<managym::state::ability::EffectValue>,
) {
    use managym::state::card::{CardType, StaticScope};
    let mut aura = witness(
        title,
        &[CardType::Enchantment],
        "{1}",
        vec![continuous(StaticScope::Attached, vec![change])],
    );
    aura.subtypes.push("Aura".into());
    let aura = layer_fixture(s, "Gray Ogre", aura);
    let attached = s.game().permanent_object(target);
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = attached.map(managym::state::game_object::AttachmentTarget::Permanent);
}

#[test]
fn cr_613_9_independent_flying_changes_follow_timestamp_order() {
    for (grant_first, temporary_loss) in
        [(true, false), (false, false), (true, true), (false, true)]
    {
        let (mut s, ogre) = ogre_scenario();
        let grant = |s: &mut Scenario| {
            layer_aura(
                s,
                ogre,
                "Flying Aura",
                Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
            )
        };
        let remove = |s: &mut Scenario| {
            if temporary_loss {
                until_end_of_turn(
                    s,
                    ogre,
                    Modification::LoseKeywords(Keywords::of(&[Keyword::Flying])),
                );
            } else {
                layer_aura(
                    s,
                    ogre,
                    "Grounding Aura",
                    Modification::LoseKeywords(Keywords::of(&[Keyword::Flying])),
                );
            }
        };
        if grant_first {
            grant(&mut s);
            remove(&mut s);
        } else {
            remove(&mut s);
            grant(&mut s);
        }
        assert_eq!(
            s.game().characteristics(ogre).keywords.has(Keyword::Flying),
            !grant_first
        );
    }
}

#[test]
fn cr_613_9_white_boost_reads_the_enchanted_color() {
    use managym::state::mana::Color;
    let mut s = five_color_setup(&["Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    white_anthem(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    layer_aura(
        &mut s,
        ogre,
        "White Aura",
        Modification::SetColors([Color::White].into()),
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
}

#[test]
fn cr_613_4b_base_stats_override_a_characteristic_defining_ability() {
    use managym::state::{card::StaticScope, predicate::CardPredicate};

    let mut s = response_priority_setup(&["Maro", "Omniscience"]);
    for basic in ["Mountain", "Island", "Forest"] {
        s.force_card_in_hand(0, basic);
    }
    let creature = s.force_permanent_on_battlefield(0, "Maro");
    assert_eq!(s.game().characteristics(creature).pt(), (3, 3));

    let enchantment = s.force_permanent_on_battlefield(0, "Omniscience");
    let humility = card_of(&s, enchantment);
    s.game_mut().state[humility].statics = vec![continuous(
        StaticScope::all(CardPredicate::creature()),
        vec![
            Modification::LoseAllAbilities,
            Modification::base_pt(Some(1), Some(1)),
        ],
    )];
    let view = s.game().characteristics(creature);
    assert!(view.abilities_lost);
    assert_eq!(view.pt(), (1, 1));

    move_card(&mut s, humility, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(creature).pt(), (3, 3));
}

#[test]
fn cr_613_6_additive_type_and_base_stats_apply_to_other_creatures() {
    use managym::state::{card::StaticScope, predicate::CardPredicate};

    let mut s = response_priority_setup(&["Beorn the Fierce", "Llanowar Elves"]);
    let elves = [0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Llanowar Elves"));
    let ruler = s.force_permanent_on_battlefield(0, "Beorn the Fierce");
    let card = card_of(&s, ruler);
    s.game_mut().state[card].statics = vec![continuous(
        StaticScope::other(CardPredicate::creature()),
        vec![
            Modification::AddSubtypes(vec!["Bear".into()]),
            Modification::base_pt(Some(2), Some(2)),
        ],
    )];

    for elf in elves {
        let view = s.game().characteristics(elf);
        assert!(view.has_subtype("Bear") && view.has_subtype("Elf") && view.has_subtype("Druid"));
        assert_eq!(view.pt(), (2, 2));
    }
    let view = s.game().characteristics(ruler);
    assert!(view.has_subtype("Bear"));
    assert_eq!(view.pt(), (6, 6));
}

#[test]
fn cr_613_4c_subtype_anthem_pumps_other_creatures_across_controllers() {
    use managym::state::{card::StaticScope, predicate::CardPredicate};

    let mut s =
        response_priority_setup(&["Gnarled Professor", "Llanowar Elves", "Magnigoth Sentry"]);
    let trees = [0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Magnigoth Sentry"));
    let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let anthem = s.force_permanent_on_battlefield(0, "Gnarled Professor");
    let card = card_of(&s, anthem);
    s.game_mut().state[card].statics = vec![
        continuous(
            StaticScope::other(CardPredicate::subtype("Treefolk")),
            vec![Modification::pump(1, 1)],
        ),
        continuous(
            StaticScope::all(CardPredicate::subtype("Saproling")),
            vec![Modification::pump(1, 1)],
        ),
    ];

    assert_eq!(s.game().characteristics(anthem).pt(), (5, 4));
    for tree in trees {
        assert_eq!(s.game().characteristics(tree).pt(), (5, 5));
    }
    assert_eq!(s.game().characteristics(elf).pt(), (1, 1));
}

fn cast_subtype_anthem(s: &mut Scenario, subtype: &str) {
    use crate::support::play::{cast_profile, choose_entry_value, resolve_top};
    use managym::state::{
        card::{SpellProfile, StaticScope},
        predicate::{CardPredicate, SourceRelation},
    };

    // Keep the printed as-enters choice and apply the penalty to both players.
    let card = move_to_hand(s, "An Unexpected Party");
    s.game_mut().state[card].statics = vec![continuous(
        StaticScope::all(CardPredicate::creature().with_source(SourceRelation::ChosenSubtype)),
        vec![Modification::pump(-1, -1)],
    )];
    cast_profile(s, card, SpellProfile::Front);
    resolve_top(s);
    choose_entry_value(s, subtype);
    assert!(permanent_of(s, card).is_some());
}

#[test]
fn cr_611_3a_each_anthem_reads_its_own_chosen_type() {
    let mut s = response_priority_setup(&[
        "An Unexpected Party",
        "Gray Ogre",
        "Courageous Goblin",
        "Hill Giant",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let goblin = s.force_permanent_on_battlefield(1, "Courageous Goblin");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");

    s.set_player_mana_pool(0, "WWWWWWWW");
    cast_subtype_anthem(&mut s, "Ogre");
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 1));
    assert_eq!(s.game().characteristics(goblin).pt(), (2, 2));

    cast_subtype_anthem(&mut s, "Goblin");
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 1));
    assert_eq!(s.game().characteristics(giant).pt(), (3, 3));
    assert_eq!(s.game().characteristics(goblin).pt(), (1, 1));
}

#[test]
fn cr_611_3a_chosen_type_anthem_applies_to_later_entrants() {
    use crate::support::play::play_and_settle;

    let mut s = response_priority_setup(&["An Unexpected Party", "Gray Ogre", "Hill Giant"]);
    cast_subtype_anthem(&mut s, "Ogre");
    let ogre = play_and_settle(&mut s, "Gray Ogre");
    let giant = play_and_settle(&mut s, "Hill Giant");

    let ogre = permanent_of(&s, ogre).unwrap();
    let giant = permanent_of(&s, giant).unwrap();
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 1));
    assert_eq!(s.game().characteristics(giant).pt(), (3, 3));
}

/// Forge `humility_removesAndRestoresKeywordsAndAbilities`: a Humility
/// witness removes Serra Angel's keywords (layer 6) and makes it 1/1 (layer
/// 7b); both return when the witness leaves the battlefield.
#[test]
fn cr_613_humility_removes_keywords_and_power_until_it_leaves() {
    use managym::state::card::{CardType, StaticScope};
    use managym::state::predicate::CardPredicate;

    let mut s = Scenario::new(
        deck_of("Plains", "Serra Angel"),
        deck(&[("Mountain", 40)]),
        613_104,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    let printed = s.game().characteristics(angel);
    assert!(printed.keywords.has(Keyword::Flying) && printed.keywords.has(Keyword::Vigilance));
    assert_eq!(printed.pt(), (4, 4));

    let humility = layer_fixture(
        &mut s,
        "Plains",
        witness(
            "Humility",
            &[CardType::Enchantment],
            "{2}{W}{W}",
            vec![continuous(
                StaticScope::all(CardPredicate::creature()),
                vec![
                    Modification::LoseAllAbilities,
                    Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(1)),
                        toughness: Some(EffectValue::Fixed(1)),
                    },
                ],
            )],
        ),
    );
    let humbled = s.game().characteristics(angel);
    assert!(!humbled.keywords.has(Keyword::Flying));
    assert!(!humbled.keywords.has(Keyword::Vigilance));
    assert_eq!(humbled.pt(), (1, 1));

    let object = card_of(&s, humility);
    move_card(&mut s, object, ZoneType::Graveyard);
    let restored = s.game().characteristics(angel);
    assert!(restored.keywords.has(Keyword::Flying) && restored.keywords.has(Keyword::Vigilance));
    assert_eq!(restored.pt(), (4, 4));
}

/// Forge `bloodMoon_landTypeChangeRemovesIntrinsicAbilitiesAndRestores`:
/// under a Blood Moon witness a nonbasic land is a Mountain with only the
/// Mountain's mana ability (CR 305.7); a basic land is unaffected; the land
/// gets its own abilities back when the witness leaves. Tranquil Cove stands
/// in for Command Tower.
#[test]
fn cr_305_7_blood_moon_replaces_a_nonbasic_lands_abilities_until_it_leaves() {
    use managym::state::{
        ability::Condition,
        card::{CardType, StaticAbility, StaticLandType},
        predicate::CardPredicate,
    };

    let mut s = Scenario::new(
        deck(&[("Tranquil Cove", 20), ("Forest", 10), ("Mountain", 10)]),
        deck(&[("Mountain", 40)]),
        305_007,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let cove = s.force_permanent_on_battlefield(0, "Tranquil Cove");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let own = s.game().characteristics(cove);
    assert!(!own.has_subtype("Mountain"));
    assert!(!own.triggered_abilities.is_empty());
    let own_mana = own.activated_abilities.clone();

    let moon = layer_fixture(
        &mut s,
        "Mountain",
        witness(
            "Blood Moon",
            &[CardType::Enchantment],
            "{2}{R}",
            vec![StaticAbility::SetsLandType(StaticLandType {
                predicate: CardPredicate::nonbasic_land(),
                subtype: "Mountain".into(),
                condition: Some(Condition::Always),
            })],
        ),
    );
    let mooned = s.game().characteristics(cove);
    assert!(mooned.has_subtype("Mountain"));
    assert!(mooned.triggered_abilities.is_empty());
    let [only] = mooned.activated_abilities.as_slice() else {
        panic!("a Mountain has exactly one mana ability");
    };
    assert!(matches!(
        only.effects.as_slice(),
        [managym::state::ability::Effect::AddMana { mana, .. }]
            if *mana == managym::state::mana::Mana::parse("R")
    ));
    assert!(!s.game().characteristics(forest).has_subtype("Mountain"));

    let object = card_of(&s, moon);
    move_card(&mut s, object, ZoneType::Graveyard);
    let restored = s.game().characteristics(cove);
    assert!(!restored.has_subtype("Mountain"));
    assert_eq!(restored.activated_abilities, own_mana);
}

#[test]
fn second_confiscate_wins_until_it_leaves() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, move_card},
        inspect::permanent,
        play::{cast, cast_card, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Confiscate", "Quakestrider Ceratops"]);
    let ceratops = s.force_permanent_on_battlefield(1, "Quakestrider Ceratops");
    let later = force_new_card_in_hand(&mut s, 1, "Confiscate");
    cast(&mut s, "Confiscate");
    assert!(s.choose_target(Target::Permanent(ceratops)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, ceratops).controller, PlayerId(0));

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "4UU");
    cast_card(&mut s, later);
    assert!(s.choose_target(Target::Permanent(ceratops)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, ceratops).controller, PlayerId(1));

    move_card(&mut s, later, ZoneType::Graveyard);
    assert_eq!(permanent(&s, ceratops).controller, PlayerId(0));
}
