//! Observation coverage for Scene's direct reads from Game. These typed
//! declarations force a decision on schema changes without building an Observation.
use super::{EdgeKind, TextTerm};
use crate::agent::observation::{
    CardData, CharacteristicsData, PermanentData, PlayerData, SpellData, StackObjectData, TurnData,
};

#[derive(Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
enum Coverage {
    Column(&'static str),
    Program,
    Term(TextTerm),
    EffectNode,
    Edge(EdgeKind),
    Node,
    Definition,
    Derived(&'static str),
    Omitted(&'static str),
}

use Coverage::*;

macro_rules! coverage {
    ($table:ident, $record:ident { $($field:ident => $projection:expr),+ $(,)? }) => {
        const _: fn($record) = |$record { $($field: _,)+ }| {};
        const $table: &[(&str, Coverage)] = &[$((stringify!($field), $projection)),+];
    };
}

coverage!(TURN, TurnData {
    creature_died_this_turn => Derived("either player has a current CreaturesDied history fact"),
    day_night => Program,
    turn_number => Column("turn"),
    phase => Column("phase"),
    step => Column("step"),
    active_player_id => Derived("Player.active"),
    agent_player_id => Derived("Player.is_viewer"),
    last_turn_player_id => Term(TextTerm::WasActiveLastTurn),
});

coverage!(PLAYER, PlayerData {
    player_index => Derived("seat relative to Player.is_viewer"),
    id => Node,
    is_agent => Column("is_viewer"),
    is_active => Column("active"),
    life => Column("life"),
    counters => Program,
    zone_counts => Derived("zone nodes and Player hand_count and library_count"),
    graveyard_lessons => Derived("graveyard definitions"),
    combat_mana => Program,
    mana => Program,
    lesson_mana => Program,
    restricted_mana => Program,
    pooled_mana_classes => Program,
    hand_only_until => EffectNode,
    spent_graveyard_types => Term(TextTerm::SpentGraveyardType),
    combat_damage_sources => Term(TextTerm::CombatDamageSource),
    no_maximum_hand_size => EffectNode,
    enduring_story => Term(TextTerm::EnduringStory),
    hexproof => Derived("effect nodes and player static rules in definitions"),
    known_hand => Node,
    known_library => Node,
    main_counts => Omitted("visible zones and the unseen pool already account for the live inventory"),
    unseen_counts => Node,
    sideboard_counts => Omitted("only remaining sideboard cards can still be accessed"),
    remaining_sideboard_counts => Node,
    keeps_red_mana => EffectNode,
    turn_history => Program,
    noncombat_damage_taken_last_turn => Derived("previous-turn NoncombatDamageTaken count"),
    spells_cast => Derived("current SpellsCast count"),
    spells_cast_last_turn => Derived("previous-turn SpellsCast count"),
    extra_turns => Term(TextTerm::ExtraTurn),
    additional_combats => Term(TextTerm::AdditionalCombat),
    additional_end_steps => Term(TextTerm::AdditionalEndSteps),
    effects => EffectNode,
});

coverage!(PERMANENT, PermanentData {
    chosen => Program,
    front_mana_value => Column("mana_value"),
    back_face_up => Definition,
    characteristics => Derived("CharacteristicsData coverage below"),
    object_id => Node,
    owner_id => Column("viewer_owns"),
    is_token => Column("is_token"),
    colors => Term(TextTerm::EffectiveColors),
    keyword_counter_timestamps => Omitted("layered characteristics already resolve timestamp order"),
    transforms => Term(TextTerm::Transforms),
    id => Node,
    registry_key => Definition,
    controller_id => Column("viewer_controls"),
    tapped => Column("tapped"),
    damage => Column("damage"),
    is_summoning_sick => Column("summoning_sick"),
    plus1_counters => Column("plus_one_counters"),
    cant_be_blocked_this_turn => Program,
    is_animated => Derived("shown definition and effective types"),
    has_exile_link => Edge(EdgeKind::Answers),
    exile_if_dies_this_turn => EffectNode,
    attacking => Column("attacking"),
    blocked => Column("blocked"),
    entry_controller_id => Edge(EdgeKind::Answers),
    first_strike_participant => Term(TextTerm::FirstStrikeParticipant),
    dealt_combat_damage => Term(TextTerm::DealtCombatDamage),
    exhausted_abilities => Column("exhausted_abilities"),
    power_up_activations => Term(TextTerm::PowerUpActivations),
    once_each_turn_used => Derived("UsedAbility and AbilityTriggered programs"),
    loyalty_activated_this_turn => Term(TextTerm::LoyaltyActivatedThisTurn),
    granted_firebending => Term(TextTerm::GrantedFirebending),
    temp_subtypes => Term(TextTerm::EffectiveSubtypes),
    counters => Program,
    counters_put_this_turn => Term(TextTerm::CounterPutThisTurn),
    attached_to => Edge(EdgeKind::Attached),
    name => Term(TextTerm::EffectiveName),
    creature_types => Term(TextTerm::EffectiveSubtypes),
    is_granted_land => Derived("shown definition and effective types"),
    blocking => Edge(EdgeKind::Blocks),
    attacked_permanent => Edge(EdgeKind::Attacks),
    abilities_lost => Term(TextTerm::AbilitiesLost),
    hexproof_from => Program,
    protection_from => Program,
    face_down => Column("face_down"),
    used_abilities => Term(TextTerm::UsedAbility),
    combat_damage_to_players => Edge(EdgeKind::Answers),
    damaged_permanents => Edge(EdgeKind::Answers),
    crewed_vehicles => Edge(EdgeKind::Answers),
    chosen_permanents => Edge(EdgeKind::Answers),
    ability_resolutions => Term(TextTerm::AbilityResolved),
    dealt_damage_this_turn => Term(TextTerm::DealtDamageThisTurn),
    entered_this_turn => Term(TextTerm::EnteredThisTurn),
    attacked_this_turn => Term(TextTerm::AttackedThisTurn),
    kicked => Column("kicked"),
    effects => EffectNode,
    timestamp => Omitted("layered characteristics already resolve timestamp order"),
    copy => EffectNode,
});

coverage!(CHARACTERISTICS, CharacteristicsData {
    printed_loyalty => Definition,
    name => Definition,
    text_box => Definition,
    power => Column("power"),
    toughness => Column("toughness"),
    is_legendary => Column("is_legendary"),
    is_ally => Term(TextTerm::EffectiveSubtypes),
    is_lesson => Term(TextTerm::EffectiveSubtypes),
    ward_cost => Term(TextTerm::Ward),
    ward_life => Term(TextTerm::Ward),
    ward_program => Term(TextTerm::Ward),
    kicker_cost => Definition,
    card_types => Term(TextTerm::EffectiveCharacteristics),
    keywords => Term(TextTerm::EffectiveCharacteristics),
    mana_cost => Definition,
});

coverage!(CARD, CardData {
    characteristics => Derived("CharacteristicsData coverage above"),
    zone => Column("zone"),
    owner_id => Column("viewer_owns"),
    id => Node,
    registry_key => Definition,
    is_token => Column("is_token"),
    face_down => Column("face_down"),
    cast_permissions => Program,
    x => Omitted("legacy stack-spell JSON field; live non-stack cards have no announced X"),
    from_battlefield_this_turn => Term(TextTerm::FromBattlefieldThisTurn),
    put_into_graveyard_this_turn => Term(TextTerm::PutIntoGraveyardThisTurn),
    counters => Program,
});

coverage!(STACK_OBJECT, StackObjectData {
    combat_damage_to_players => Edge(EdgeKind::Answers),
    source_power => Program,
    paid_amount => Program,
    mana_spent => Program,
    ability_resolutions => Term(TextTerm::AbilityResolved),
    description => Derived("stacked spell or ability instructions and their bindings"),
    stack_object_id => Node,
    kind => Derived("stacked Object or Effect node and its instructions"),
    controller_id => Column("viewer_controls"),
    source_card_registry_key => Definition,
    source_permanent_id => Edge(EdgeKind::Source),
    chosen_mode => Derived("the chosen mode's instructions on the stack"),
    ability_index => Derived("the chosen ability's instructions on the stack"),
    targets => Edge(EdgeKind::Answers),
    x => Column("x"),
    granted_keywords => Term(TextTerm::EffectiveCharacteristics),
    kicked => Column("kicked"),
    sneak_defender => Edge(EdgeKind::Attacks),
    from_prepared => Column("from_prepared"),
    flashback => Program,
    spell => Derived("SpellData coverage below for stacked Object nodes"),
});

coverage!(SPELL, SpellData {
    object_id => Node,
    owner_id => Column("viewer_owns"),
    registry_key => Definition,
    is_copy => Column("is_copy"),
    has_announced_x => Derived("definition's mana cost or replicate ability"),
    cast_from_graveyard => Term(TextTerm::CastFrom),
    effective_mana_value => Column("mana_value"),
    characteristics => Derived("CharacteristicsData coverage above"),
});

// Keep type checking the declarations in production builds.
const _: () = {
    let _ = (
        TURN,
        PLAYER,
        PERMANENT,
        CHARACTERISTICS,
        CARD,
        STACK_OBJECT,
        SPELL,
    );
};

#[cfg(test)]
#[test]
fn scene_coverage_columns_and_gap_count() {
    use super::nodes::NodeKind;

    let columns: std::collections::HashMap<_, _> =
        super::nodes::columns(true).into_iter().collect();
    let words = super::vocabulary_words();
    let mut omissions = Vec::new();
    for (record, kind, fields) in [
        ("TurnData", NodeKind::Turn, TURN),
        ("PlayerData", NodeKind::Player, PLAYER),
        ("PermanentData", NodeKind::Object, PERMANENT),
        ("CharacteristicsData", NodeKind::Object, CHARACTERISTICS),
        ("CardData", NodeKind::Object, CARD),
        ("StackObjectData", NodeKind::Object, STACK_OBJECT),
        ("SpellData", NodeKind::Object, SPELL),
    ] {
        for &(field, projection) in fields {
            match projection {
                Column(name) => assert!(
                    columns[&kind.word()].iter().any(|column| column.0 == name),
                    "{record}.{field} uses missing Scene column {name}"
                ),
                Term(term) => assert!(words.contains(&term.word())),
                Edge(kind) => assert!(words.contains(&kind.word())),
                Derived(reason) => assert!(!reason.is_empty(), "{record}.{field}"),
                Omitted(reason) => {
                    assert!(!reason.is_empty(), "{record}.{field}");
                    omissions.push((record, field));
                }
                Program | EffectNode | Node | Definition => {}
            }
        }
    }
    for name in ["viewer_controls", "x"] {
        assert!(
            columns[&NodeKind::Effect.word()]
                .iter()
                .any(|column| column.0 == name),
            "StackObjectData uses missing Effect column {name}"
        );
    }
    assert_eq!(omissions.len(), 5, "Scene omissions: {omissions:?}");
}

#[cfg(test)]
#[test]
fn every_history_reads_bit_maps_to_a_scene_fact() {
    use super::{admit_words, field, program, variant, AnswerLabel};
    use crate::{
        agent::effect_execution::ManaSpent,
        flow::{
            history_reads::{HistoryReads, PlayerHistoryFact},
            turn::Bending,
        },
        state::{
            ability::{HistoryTurn, KeywordAction, TurnCount},
            card::Keyword,
        },
    };

    let mut covered = 0;
    for &(name, bit) in HistoryReads::OBJECT_FACTS {
        use TextTerm::*;
        let words = match bit {
            HistoryReads::FIRST_TAP => vec![TappedThisTurn.word()],
            HistoryReads::DAMAGE_TAKEN => vec![DealtDamageThisTurn.word()],
            HistoryReads::DAMAGE_DEALT => vec![HasDealtDamageThisTurn.word()],
            HistoryReads::COUNTERS_PUT | HistoryReads::SOURCE_COUNTERS_PUT => {
                vec![CounterPutThisTurn.word()]
            }
            HistoryReads::ATTACKS => vec![AttackedThisTurn.word()],
            HistoryReads::ENTRY | HistoryReads::ENTERED_PERMANENTS => {
                vec![EnteredThisTurn.word()]
            }
            HistoryReads::DAMAGE_PAIRS => vec![AnswerLabel::Damaged.word()],
            HistoryReads::COMBAT_HITS => {
                vec![
                    AnswerLabel::DealtCombatDamageTo.word(),
                    CombatDamageSource.word(),
                ]
            }
            HistoryReads::CREWED => vec![AnswerLabel::Crewed.word()],
            HistoryReads::GRAVEYARD_ARRIVAL => {
                vec![
                    PutIntoGraveyardThisTurn.word(),
                    FromBattlefieldThisTurn.word(),
                ]
            }
            HistoryReads::SOURCE_COMBAT_DAMAGE => vec![DealtCombatDamage.word()],
            HistoryReads::DISCARDED => vec![DiscardedThisTurn.word()],
            HistoryReads::MANA_SPENT => program(&ManaSpent {
                amounts: [1, 0, 0, 0, 0, 0],
                entry_counters: 1,
                gains: vec![Keyword::Haste],
                copies: 1,
            })
            .unwrap(),
            _ => panic!("unmapped object history bit {name}"),
        };
        assert!(bit.is_power_of_two() && covered & bit == 0, "{name}");
        assert!(!words.is_empty(), "{name}");
        admit_words(words).unwrap_or_else(|error| panic!("{name}: {error}"));
        covered |= bit;
    }
    assert_eq!(covered, HistoryReads::OBJECT_MASK);
    assert!(covered < (1 << PlayerHistoryFact::offset(HistoryTurn::ThisTurn)));

    for when in [HistoryTurn::ThisTurn, HistoryTurn::LastTurn] {
        let mut player_bits = 0;
        for &fact in PlayerHistoryFact::ALL {
            use PlayerHistoryFact::*;
            let mut words = match fact {
                Attacked => vec![field("attacked")],
                LandEntered => vec![field("land_entered")],
                Warped => vec![field("warped_this_turn")],
                FlippedCoin => vec![field("flipped_coin")],
                LifeGains => vec![field("life_gains")],
                ManaSpentCasting => vec![field("mana_spent_casting")],
                PermanentsLeft => vec![field("permanents_left")],
                NonlandPermanentsLeft => vec![field("nonland_permanents_left")],
                ExhaustActivations => vec![field("exhaust_abilities_activated")],
                MaxAttackBatchPower => vec![field("max_attack_batch_power")],
                CombatPhases => vec![field("combat_phases")],
                EndSteps => vec![field("end_steps")],
                Bent => Bending::ALL
                    .iter()
                    .flat_map(|kind| program(kind).unwrap())
                    .collect(),
                Scried => program(&KeywordAction::Scry).unwrap(),
                Surveilled => program(&KeywordAction::Surveil).unwrap(),
                SearchedLibrary => program(&KeywordAction::Search).unwrap(),
                Proliferated => program(&KeywordAction::Proliferate).unwrap(),
                PermanentsSacrificed => program(&TurnCount::PermanentsSacrificed).unwrap(),
                CardsDrawn => program(&TurnCount::CardsDrawn).unwrap(),
                LifeLost => program(&TurnCount::LifeLost).unwrap(),
                LifeGained => program(&TurnCount::LifeGained).unwrap(),
                CreaturesDied => program(&TurnCount::CreaturesDied).unwrap(),
                LoyaltyActivations => program(&TurnCount::LoyaltyActivations).unwrap(),
                CardsDiscarded => program(&TurnCount::CardsDiscarded).unwrap(),
                CardsFromLibraryToGraveyard => {
                    program(&TurnCount::CardsFromLibraryToGraveyard).unwrap()
                }
                NoncombatDamageTaken => program(&TurnCount::NoncombatDamageTaken).unwrap(),
                PlusOneCountersPutOnCreatures => {
                    program(&TurnCount::PlusOneCountersPutOnCreatures).unwrap()
                }
                CombatDamageTaken => program(&TurnCount::CombatDamageTaken).unwrap(),
                EquipActivations => program(&TurnCount::EquipActivations).unwrap(),
                SpellsCast => program(&TurnCount::SpellsCast).unwrap(),
            };
            assert!(!words.is_empty(), "{fact:?}");
            if when == HistoryTurn::LastTurn {
                words.push(variant("HistoryTurn::LastTurn"));
            }
            let bit = fact.bit(when);
            assert_eq!((covered | player_bits) & bit, 0, "{fact:?}");
            admit_words(words).unwrap_or_else(|error| panic!("{fact:?}: {error}"));
            player_bits |= bit;
        }
        assert_eq!(
            player_bits,
            PlayerHistoryFact::ALL_MASK << PlayerHistoryFact::offset(when)
        );
        covered |= player_bits;
    }
}
