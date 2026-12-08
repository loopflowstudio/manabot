//! Observation coverage for Scene's direct reads from Game. These typed
//! declarations force a decision on schema changes without building an Observation.
use super::{EdgeKind, TextTerm};
use crate::agent::observation::{CharacteristicsData, PermanentData, PlayerData, TurnData};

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
    Gap(&'static str),
}

use Coverage::*;

macro_rules! coverage {
    ($table:ident, $record:ident { $($field:ident => $projection:expr),+ $(,)? }) => {
        const _: fn($record) = |$record { $($field: _,)+ }| {};
        const $table: &[(&str, Coverage)] = &[$((stringify!($field), $projection)),+];
    };
}

coverage!(TURN, TurnData {
    creature_died_this_turn => Gap("creature death history this turn"),
    day_night => Program,
    turn_number => Column("turn"),
    phase => Column("phase"),
    step => Column("step"),
    active_player_id => Derived("Player.active"),
    agent_player_id => Derived("Player.is_viewer"),
    last_turn_player_id => Gap("previous turn owner"),
});

coverage!(PLAYER, PlayerData {
    player_index => Derived("seat relative to Player.is_viewer"),
    id => Node,
    is_agent => Column("is_viewer"),
    is_active => Column("active"),
    life => Column("life"),
    counters => Gap("player counters"),
    zone_counts => Derived("zone nodes and Player hand_count and library_count"),
    graveyard_lessons => Derived("graveyard definitions"),
    combat_mana => Gap("combat-expiring mana"),
    mana => Program,
    lesson_mana => Gap("spend-restricted mana"),
    restricted_mana => Gap("mana by spending restriction"),
    pooled_mana_classes => Gap("mana expiry, spending restrictions and spend effects"),
    hand_only_until => Gap("hand-only casting restriction"),
    spent_graveyard_types => Gap("spent graveyard play by type"),
    combat_damage_sources => Gap("combat damage history"),
    no_maximum_hand_size => EffectNode,
    enduring_story => Gap("enduring story designation"),
    hexproof => Derived("effect nodes and player static rules in definitions"),
    known_hand => Node,
    known_library => Node,
    main_counts => Gap("initial deck composition is distinct from the Scene's unseen pool"),
    unseen_counts => Node,
    sideboard_counts => Gap("initial sideboard composition"),
    remaining_sideboard_counts => Node,
    keeps_red_mana => EffectNode,
    turn_history => Gap("per-player turn history"),
    noncombat_damage_taken_last_turn => Gap("previous turn's noncombat damage"),
    spells_cast => Gap("spell count this turn"),
    spells_cast_last_turn => Gap("spell count last turn"),
    extra_turns => Gap("scheduled extra turns"),
    additional_combats => Gap("scheduled extra combat phases"),
    additional_end_steps => Gap("scheduled extra end steps"),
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
    colors => Gap("effective colors from statics"),
    keyword_counter_timestamps => Gap("keyword counter timestamp order"),
    transforms => Gap("transform count"),
    id => Node,
    registry_key => Definition,
    controller_id => Column("viewer_controls"),
    tapped => Column("tapped"),
    damage => Column("damage"),
    is_summoning_sick => Column("summoning_sick"),
    plus1_counters => Column("plus_one_counters"),
    cant_be_blocked_this_turn => Gap("unblockable grants from statics"),
    is_animated => Derived("shown definition and effective types"),
    has_exile_link => Edge(EdgeKind::Answers),
    exile_if_dies_this_turn => Gap("exile-on-death rules from statics"),
    attacking => Column("attacking"),
    blocked => Column("blocked"),
    entry_controller_id => Gap("entry controller"),
    first_strike_participant => Gap("first-strike participation"),
    dealt_combat_damage => Gap("combat damage dealt this turn"),
    exhausted_abilities => Column("exhausted_abilities"),
    power_up_activations => Term(TextTerm::PowerUpActivations),
    once_each_turn_used => Gap("once-each-turn activations and triggers"),
    loyalty_activated_this_turn => Gap("loyalty ability use this turn"),
    granted_firebending => Gap("firebending granted by statics"),
    temp_subtypes => Gap("subtypes added by statics"),
    counters => Program,
    counters_put_this_turn => Term(TextTerm::CounterPutThisTurn),
    attached_to => Edge(EdgeKind::Attached),
    name => Gap("name set by statics"),
    creature_types => Gap("creature types set by statics"),
    is_granted_land => Derived("shown definition and effective types"),
    blocking => Edge(EdgeKind::Blocks),
    attacked_permanent => Edge(EdgeKind::Attacks),
    abilities_lost => Gap("ability loss from statics"),
    hexproof_from => Gap("effective conditional hexproof"),
    protection_from => Gap("effective conditional protection"),
    face_down => Column("face_down"),
    used_abilities => Gap("which abilities have reached their limit"),
    combat_damage_to_players => Gap("players dealt combat damage this turn"),
    damaged_permanents => Gap("permanents dealt damage this turn"),
    crewed_vehicles => Gap("vehicles crewed this turn"),
    chosen_permanents => Edge(EdgeKind::Answers),
    ability_resolutions => Gap("ability resolution counts"),
    dealt_damage_this_turn => Gap("damage taken this turn after damage is removed"),
    entered_this_turn => Term(TextTerm::EnteredThisTurn),
    attacked_this_turn => Gap("attack history beyond the current combat"),
    kicked => Column("kicked"),
    effects => EffectNode,
    timestamp => Gap("static and attachment timestamp order"),
    copy => EffectNode,
});

coverage!(CHARACTERISTICS, CharacteristicsData {
    printed_loyalty => Definition,
    name => Definition,
    text_box => Definition,
    power => Column("power"),
    toughness => Column("toughness"),
    is_legendary => Column("is_legendary"),
    is_ally => Gap("effective Ally subtype"),
    is_lesson => Gap("effective Lesson subtype"),
    ward_cost => Gap("effective ward mana cost"),
    ward_life => Gap("effective ward life cost"),
    ward_program => Gap("effective ward program"),
    kicker_cost => Definition,
    card_types => Term(TextTerm::EffectiveCharacteristics),
    keywords => Term(TextTerm::EffectiveCharacteristics),
    mana_cost => Definition,
});

// Keep type checking the declarations in production builds.
const _: () = {
    let _ = (TURN, PLAYER, PERMANENT, CHARACTERISTICS);
};

#[cfg(test)]
#[test]
fn scene_coverage_columns_and_gap_count() {
    use super::nodes::NodeKind;

    let columns: std::collections::HashMap<_, _> =
        super::nodes::columns(true).into_iter().collect();
    let words = super::vocabulary_words();
    let mut gaps = Vec::new();
    for (record, kind, fields) in [
        ("TurnData", NodeKind::Turn, TURN),
        ("PlayerData", NodeKind::Player, PLAYER),
        ("PermanentData", NodeKind::Object, PERMANENT),
        ("CharacteristicsData", NodeKind::Object, CHARACTERISTICS),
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
                Gap(reason) => gaps.push(format!("{record}.{field}: {reason}")),
                Program | EffectNode | Node | Definition => {}
            }
        }
    }
    assert_eq!(gaps.len(), 50, "Scene gaps:\n{}", gaps.join("\n"));
}
