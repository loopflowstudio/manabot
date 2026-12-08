//! Per-object history that can affect rules in this match.

use std::sync::LazyLock;

use serde::Serialize;
use serde_json::Value;

use crate::{
    cards::content_pack::{default_content_pack, ContentPack},
    state::{
        ability::EffectiveTrigger,
        card::{ActivatedAbilityDefinition, CardDefId},
        predicate::CardPredicate,
    },
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HistoryReads(u16);

impl HistoryReads {
    pub(super) const FIRST_TAP: u16 = 1 << 0;
    pub(super) const DAMAGE_TAKEN: u16 = 1 << 1;
    pub(super) const DAMAGE_DEALT: u16 = 1 << 2;
    pub(super) const COUNTERS_PUT: u16 = 1 << 3;
    pub(super) const ATTACKS: u16 = 1 << 4;
    pub(super) const ENTRY: u16 = 1 << 5;
    pub(super) const DAMAGE_PAIRS: u16 = 1 << 6;
    pub(super) const COMBAT_HITS: u16 = 1 << 7;
    pub(super) const CREWED: u16 = 1 << 8;
    pub(super) const GRAVEYARD_ARRIVAL: u16 = 1 << 9;
    pub(super) const SOURCE_COMBAT_DAMAGE: u16 = 1 << 10;
    pub(super) const SOURCE_COUNTERS_PUT: u16 = 1 << 11;
    pub(super) const ENTERED_PERMANENTS: u16 = 1 << 12;
    pub(super) const ALL: Self = Self(u16::MAX);
    const SOURCE_FACTS: u16 = Self::SOURCE_COMBAT_DAMAGE | Self::SOURCE_COUNTERS_PUT;

    #[inline]
    pub(super) fn reads(self, facts: u16) -> bool {
        self.0 & facts != 0
    }

    pub(super) fn include(&mut self, reads: Self) {
        self.0 |= reads.0;
    }

    /// Known definitions gate source-only reads on the effective ability.
    /// Unknown definitions keep the conservative pool gate.
    pub(super) fn for_pool(self) -> Self {
        if self == Self::ALL {
            self
        } else {
            Self(self.0 & !Self::SOURCE_FACTS)
        }
    }

    pub(super) fn definition(id: CardDefId) -> Self {
        static READS: LazyLock<Vec<HistoryReads>> = LazyLock::new(catalog_reads);
        READS.get(id.0 as usize).copied().unwrap_or(Self::ALL)
    }

    pub(super) fn program(program: &impl Serialize) -> Self {
        let Ok(value) = serde_json::to_value(program) else {
            return Self::ALL;
        };
        let mut reads = Self::default();
        reads.walk(&value, &mut |_, _| {});
        reads
    }

    pub(super) fn source_abilities(
        triggered: &[EffectiveTrigger],
        activated: &[ActivatedAbilityDefinition],
        possible: Self,
    ) -> Self {
        let mut facts = 0;
        if activated
            .iter()
            .any(|ability| ability.restrictions.power_up)
        {
            facts |= Self::ENTRY;
        }
        if possible.reads(Self::SOURCE_FACTS) {
            for trigger in triggered {
                facts |= Self::program(&trigger.ability).0 & Self::SOURCE_FACTS;
            }
            for ability in activated {
                facts |= Self::program(ability).0 & Self::SOURCE_FACTS;
            }
        }
        Self(facts)
    }

    /// Walk the rules tree also used by the content digest. This visits
    /// predicates under costs, selectors, grants, replacements, inset spells
    /// and nested programs without maintaining a second tree traversal.
    fn walk(&mut self, value: &Value, dependency: &mut impl FnMut(&str, &str)) {
        static ANY_PREDICATE: LazyLock<Value> =
            LazyLock::new(|| serde_json::to_value(CardPredicate::default()).unwrap());
        static LAND_PREDICATE: LazyLock<Value> =
            LazyLock::new(|| serde_json::to_value(CardPredicate::land()).unwrap());

        match value {
            Value::Object(fields) => {
                for (field, value) in fields {
                    self.0 |= match (field.as_str(), value) {
                        ("BecomesTapped", body) if body["first_this_turn"] == true => {
                            Self::FIRST_TAP
                        }
                        ("Attacks", body) if !body["nth"].is_null() => Self::ATTACKS,
                        ("dealt_damage_this_turn", Value::Bool(true)) => Self::DAMAGE_TAKEN,
                        ("has_dealt_damage_this_turn", Value::Bool(true)) => Self::DAMAGE_DEALT,
                        ("counter_put_by_you_this_turn", value) if !value.is_null() => {
                            Self::COUNTERS_PUT
                        }
                        ("attacked_this_turn", Value::Bool(true)) => Self::ATTACKS,
                        ("AttackedThisTurn", predicate) if *predicate != *ANY_PREDICATE => {
                            Self::ATTACKS
                        }
                        ("entered_this_turn", Value::Bool(true)) => Self::ENTRY,
                        ("PermanentEnteredThisTurn", predicate)
                            if *predicate != *LAND_PREDICATE =>
                        {
                            Self::ENTERED_PERMANENTS
                        }
                        (
                            "from_battlefield_this_turn" | "put_into_graveyard_this_turn",
                            Value::Bool(true),
                        ) => Self::GRAVEYARD_ARRIVAL,
                        ("DealtCombatDamageBy", _) => Self::COMBAT_HITS,
                        ("CrewedByThis", _) => Self::CREWED,
                        ("PutCounterOnSourceThisTurn", _) => Self::SOURCE_COUNTERS_PUT,
                        (
                            "token_name" | "emblem_key" | "back_face" | "result",
                            Value::String(name),
                        ) => {
                            dependency(field, name);
                            0
                        }
                        _ => 0,
                    };
                    self.walk(value, dependency);
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.walk(item, dependency);
                }
            }
            Value::String(variant) => {
                self.0 |= match variant.as_str() {
                    "CreatureDamagedByThis" => Self::DAMAGE_PAIRS,
                    "DamagedBySourceInCombat" => Self::COMBAT_HITS,
                    "CreaturesAttackedThisTurn" => Self::ATTACKS,
                    "SourceDealtCombatDamage" => Self::SOURCE_COMBAT_DAMAGE,
                    _ => 0,
                };
            }
            _ => {}
        }
    }
}

fn catalog_reads() -> Vec<HistoryReads> {
    let pack = default_content_pack();
    let mut dependencies = Vec::with_capacity(pack.len());
    let mut catalog: Vec<_> =
        pack.definitions()
            .map(|definition| {
                let mut children = Vec::new();
                let mut reads = HistoryReads::default();
                if let Ok(value) = serde_json::to_value(definition) {
                    reads.walk(&value, &mut |field, name| match definition_reference(
                        pack, field, name,
                    ) {
                        Some(id) => children.push(id.0 as usize),
                        None => children.push(pack.len()),
                    });
                } else {
                    reads = HistoryReads::ALL;
                }
                dependencies.push(children);
                reads
            })
            .collect();

    // Definitions may create each other. Propagate until no row gains a bit.
    loop {
        let mut changed = false;
        for (id, children) in dependencies.iter().enumerate() {
            let mut reads = catalog[id];
            for &child in children {
                reads.include(catalog.get(child).copied().unwrap_or(HistoryReads::ALL));
            }
            changed |= reads.0 != catalog[id].0;
            catalog[id] = reads;
        }
        if !changed {
            return catalog;
        }
    }
}

fn definition_reference(pack: &ContentPack, field: &str, name: &str) -> Option<CardDefId> {
    match field {
        "token_name" => pack.token_id(name),
        "emblem_key" => pack.emblem_id(name),
        _ => pack.definition_id(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ability::Condition;

    #[test]
    fn catalog_history_readers() {
        // A new reader variant needs a catalog witness for the fact it reads.
        let cases = [
            (
                HistoryReads::FIRST_TAP,
                "FIRST_TAP",
                "msh.captain_america_living_legend",
            ),
            (
                HistoryReads::DAMAGE_TAKEN,
                "DAMAGE_TAKEN",
                "fin.qutrub_forayer",
            ),
            (
                HistoryReads::DAMAGE_DEALT,
                "DAMAGE_DEALT",
                "msh.red_guardian_super_soldier",
            ),
            (HistoryReads::COUNTERS_PUT, "COUNTERS_PUT", "msh.kid_loki"),
            (
                HistoryReads::ATTACKS,
                "ATTACKS",
                "khm.varragoth_bloodsky_sire",
            ),
            (HistoryReads::ENTRY, "ENTRY", "fra.gallia_the_merrymaker"),
            (
                HistoryReads::DAMAGE_PAIRS,
                "DAMAGE_PAIRS",
                "dka.predator_ooze",
            ),
            (HistoryReads::COMBAT_HITS, "COMBAT_HITS", "fin.blitzball"),
            (HistoryReads::CREWED, "CREWED", "fin.balthier_and_fran"),
            (
                HistoryReads::GRAVEYARD_ARRIVAL,
                "GRAVEYARD_ARRIVAL",
                "msh.night_nurse_healer_of_heroes",
            ),
            (
                HistoryReads::SOURCE_COMBAT_DAMAGE,
                "SOURCE_COMBAT_DAMAGE",
                "fra.ruric_thar_magecrusher",
            ),
            (
                HistoryReads::SOURCE_COUNTERS_PUT,
                "SOURCE_COUNTERS_PUT",
                "sos.fractal_tender",
            ),
            (
                HistoryReads::ENTERED_PERMANENTS,
                "ENTERED_PERMANENTS",
                "msh.iron_man_master_of_machines",
            ),
        ];
        let pack = default_content_pack();
        for (fact, name, key) in cases {
            let (id, _) = pack
                .definition_entries()
                .find(|(_, row)| row.key == key)
                .unwrap_or_else(|| panic!("missing catalog witness {key} for {name}"));
            let reads = HistoryReads::definition(id);
            assert_ne!(reads, HistoryReads::ALL, "{key} fell back to all reads");
            assert!(reads.reads(fact), "{key} should read {name}");
        }
        let forest = pack.definition_id("Forest").unwrap();
        assert_eq!(HistoryReads::definition(forest), HistoryReads::default());
    }

    #[test]
    fn only_filtered_turn_events_read_object_history() {
        assert!(
            !HistoryReads::program(&Condition::attacked_this_turn()).reads(HistoryReads::ATTACKS)
        );
        assert!(
            HistoryReads::program(&Condition::AttackedThisTurn(CardPredicate::creature()))
                .reads(HistoryReads::ATTACKS)
        );
        assert!(!HistoryReads::program(
            &Condition::PermanentEnteredThisTurn(CardPredicate::land())
        )
        .reads(HistoryReads::ENTERED_PERMANENTS));
        assert!(HistoryReads::program(&Condition::PermanentEnteredThisTurn(
            CardPredicate::creature()
        ))
        .reads(HistoryReads::ENTERED_PERMANENTS));
    }
}
