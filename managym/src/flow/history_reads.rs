//! Turn history and spell payment facts that can affect rules in this match.

use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    cards::content_pack::default_content_pack,
    flow::statics::Characteristics,
    state::{
        ability::{HistoryTurn, TurnCount},
        card::{CardDefId, Keyword},
        permanent::PermanentHistoryFlag,
        predicate::CardPredicate,
    },
};

macro_rules! player_history_facts {
    ($($fact:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug)]
        pub(crate) enum PlayerHistoryFact {
            $($fact),+
        }

        impl PlayerHistoryFact {
            pub(crate) const ALL: &'static [Self] = &[$(Self::$fact),+];

            #[cfg(any(feature = "python", test))]
            pub(crate) const ALL_MASK: u128 = (1 << Self::ALL.len()) - 1;
        }
    };
}

player_history_facts! {
    Attacked,
    PermanentsSacrificed,
    LandEntered,
    CardsDrawn,
    Bent,
    LifeLost,
    LifeGains,
    ManaSpentCasting,
    LifeGained,
    CreaturesDied,
    PermanentsLeft,
    NonlandPermanentsLeft,
    Warped,
    LoyaltyActivations,
    ExhaustActivations,
    CardsDiscarded,
    CardsFromLibraryToGraveyard,
    Scried,
    Surveilled,
    SearchedLibrary,
    NoncombatDamageTaken,
    Proliferated,
    PlusOneCountersPutOnCreatures,
    CombatDamageTaken,
    EquipActivations,
    MaxAttackBatchPower,
    CombatPhases,
    EndSteps,
    FlippedCoin,
    SpellsCast,
    PlaysOutsideHand,
}

impl PlayerHistoryFact {
    pub(crate) const fn offset(turn: HistoryTurn) -> u32 {
        match turn {
            HistoryTurn::ThisTurn => 16,
            HistoryTurn::LastTurn => 16 + Self::ALL.len() as u32,
        }
    }

    const fn bit(self, turn: HistoryTurn) -> u128 {
        1 << (Self::offset(turn) + self as u32)
    }

    #[cfg(test)]
    pub(crate) fn reader(self, turn: HistoryTurn) -> HistoryReads {
        HistoryReads(self.bit(turn))
    }

    fn count_reads(count: &Value, turn: HistoryTurn) -> u128 {
        (match TurnCount::deserialize(count) {
            Ok(TurnCount::PermanentsSacrificed) => Self::PermanentsSacrificed,
            Ok(TurnCount::CardsDrawn) => Self::CardsDrawn,
            Ok(TurnCount::LifeLost) => Self::LifeLost,
            Ok(TurnCount::LifeGained) => Self::LifeGained,
            Ok(TurnCount::CreaturesDied) => Self::CreaturesDied,
            Ok(TurnCount::LoyaltyActivations) => Self::LoyaltyActivations,
            Ok(TurnCount::CardsDiscarded) => Self::CardsDiscarded,
            Ok(TurnCount::CardsFromLibraryToGraveyard) => Self::CardsFromLibraryToGraveyard,
            Ok(TurnCount::NoncombatDamageTaken) => Self::NoncombatDamageTaken,
            Ok(TurnCount::PlusOneCountersPutOnCreatures) => Self::PlusOneCountersPutOnCreatures,
            Ok(TurnCount::CombatDamageTaken) => Self::CombatDamageTaken,
            Ok(TurnCount::EquipActivations) => Self::EquipActivations,
            Ok(TurnCount::SpellsCast) => Self::SpellsCast,
            Ok(TurnCount::PlaysOutsideHand) => Self::PlaysOutsideHand,
            Ok(TurnCount::DamageTaken) => {
                return Self::CombatDamageTaken.bit(turn) | Self::NoncombatDamageTaken.bit(turn)
            }
            Err(_) => return 0,
        })
        .bit(turn)
    }

    fn performed_reads(actions: &Value) -> u128 {
        actions
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|action| {
                Some(match action.as_str()? {
                    "Scry" => Self::Scried,
                    "Surveil" => Self::Surveilled,
                    "Search" => Self::SearchedLibrary,
                    "Proliferate" => Self::Proliferated,
                    "Discard" => Self::CardsDiscarded,
                    "Waterbend" | "Earthbend" | "Firebend" | "Airbend" => Self::Bent,
                    _ => return None,
                })
            })
            .fold(0, |mask, fact| mask | fact.bit(HistoryTurn::ThisTurn))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HistoryReads(u128);

macro_rules! object_history_bits {
    ($($fact:ident = $bit:literal),+ $(,)?) => {
        impl HistoryReads {
            $(pub(crate) const $fact: u128 = 1 << $bit;)+

            #[cfg(test)]
            pub(crate) const OBJECT_FACTS: &'static [(&str, u128)] =
                &[$((stringify!($fact), Self::$fact)),+];

            #[cfg(test)]
            pub(crate) const OBJECT_MASK: u128 = $(Self::$fact)|+;
        }
    };
}

object_history_bits! {
    FIRST_TAP = 0,
    DAMAGE_TAKEN = 1,
    DAMAGE_DEALT = 2,
    COUNTERS_PUT = 3,
    ATTACKS = 4,
    ENTRY = 5,
    DAMAGE_PAIRS = 6,
    COMBAT_HITS = 7,
    CREWED = 8,
    GRAVEYARD_ARRIVAL = 9,
    SOURCE_COMBAT_DAMAGE = 10,
    SOURCE_COUNTERS_PUT = 11,
    ENTERED_PERMANENTS = 12,
    DISCARDED = 13,
    MANA_SPENT = 14,
}

impl HistoryReads {
    pub(super) const ALL: Self = Self(u128::MAX);
    const SOURCE_FACTS: u128 = Self::SOURCE_COMBAT_DAMAGE | Self::SOURCE_COUNTERS_PUT;

    #[inline]
    pub(crate) fn reads(self, facts: u128) -> bool {
        self.0 & facts != 0
    }

    pub(crate) fn reads_permanent(self, flag: PermanentHistoryFlag) -> bool {
        self.reads(match flag {
            PermanentHistoryFlag::TakenThisTurn => Self::DAMAGE_TAKEN,
            PermanentHistoryFlag::DealtCombat => Self::SOURCE_COMBAT_DAMAGE,
            PermanentHistoryFlag::DealtThisTurn => Self::DAMAGE_DEALT,
            PermanentHistoryFlag::TappedThisTurn => Self::FIRST_TAP,
        })
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn reads_player_history(self, turn: HistoryTurn) -> bool {
        self.reads(PlayerHistoryFact::ALL_MASK << PlayerHistoryFact::offset(turn))
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn reads_player(self, fact: PlayerHistoryFact, turn: HistoryTurn) -> bool {
        self.reads(fact.bit(turn))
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
        Self::scan(program, |_, _| {})
    }

    fn scan(program: &impl Serialize, mut dependency: impl FnMut(&str, &str)) -> Self {
        let Ok(value) = serde_json::to_value(program) else {
            return Self::ALL;
        };
        let mut reads = Self::default();
        reads.walk(&value, &mut dependency);
        reads
    }

    pub(super) fn source_abilities(view: &Characteristics, possible: Self) -> Self {
        let mut facts = 0;
        if view
            .activated_abilities
            .iter()
            .any(|ability| ability.restrictions.power_up)
        {
            facts |= Self::ENTRY;
        }
        if possible.reads(Self::SOURCE_FACTS) {
            for trigger in &view.triggered_abilities {
                facts |= Self::program(&trigger.ability).0 & Self::SOURCE_FACTS;
            }
            for ability in &view.activated_abilities {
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

        use HistoryTurn::{LastTurn, ThisTurn};
        use PlayerHistoryFact as Player;

        match value {
            Value::Object(fields) => {
                for (field, value) in fields {
                    self.0 |= match (field.as_str(), value) {
                        ("BecomesTapped", body) if body["first_this_turn"] == true => {
                            Self::FIRST_TAP
                        }
                        ("Attacks", body) if !body["nth"].is_null() => {
                            if body["attackers"].get("TotalPowerAtLeast").is_some() {
                                Self::ATTACKS | Player::MaxAttackBatchPower.bit(ThisTurn)
                            } else {
                                Self::ATTACKS
                            }
                        }
                        ("TurnHistory", body) => {
                            let turn = if body["turn"] == "LastTurn" {
                                LastTurn
                            } else {
                                ThisTurn
                            };
                            Player::count_reads(&body["count"], turn)
                        }
                        ("Draws", body) if !body["nth"].is_null() => {
                            Player::CardsDrawn.bit(ThisTurn)
                        }
                        ("Casts", body) if !body["nth"].is_null() => {
                            Player::SpellsCast.bit(ThisTurn)
                        }
                        ("GainsLife", body) if !body["nth"].is_null() => {
                            Player::LifeGains.bit(ThisTurn)
                        }
                        ("Expend", _) => Player::ManaSpentCasting.bit(ThisTurn),
                        ("ManaSpentToCast", _) => Self::MANA_SPENT,
                        ("CastThisTurn", _) => Player::SpellsCast.bit(ThisTurn),
                        ("WarpedThisTurn", _) => Player::Warped.bit(ThisTurn),
                        ("PermanentLeftThisTurn", body) => if body["nonland"] == true {
                            Player::NonlandPermanentsLeft
                        } else {
                            Player::PermanentsLeft
                        }
                        .bit(ThisTurn),
                        ("PerformedThisTurn", body) => Player::performed_reads(&body["any_of"]),
                        ("FirstOfTurn", Value::String(occurrence)) => match occurrence.as_str() {
                            "CombatPhase" => Player::CombatPhases.bit(ThisTurn),
                            "EndStep" => Player::EndSteps.bit(ThisTurn),
                            _ => 0,
                        },
                        ("SetDayNight", _) => Player::SpellsCast.bit(LastTurn),
                        ("dealt_damage_this_turn", Value::Bool(true)) => Self::DAMAGE_TAKEN,
                        ("has_dealt_damage_this_turn", Value::Bool(true)) => Self::DAMAGE_DEALT,
                        ("counter_put_by_you_this_turn", value) if !value.is_null() => {
                            Self::COUNTERS_PUT
                        }
                        ("attacked_this_turn", Value::Bool(true)) => Self::ATTACKS,
                        ("AttackedThisTurn", predicate) => {
                            if *predicate == *ANY_PREDICATE {
                                Player::Attacked.bit(ThisTurn)
                            } else {
                                Self::ATTACKS
                            }
                        }
                        ("entered_this_turn", Value::Bool(true)) => Self::ENTRY,
                        ("PermanentsEnteredThisTurnAtLeast", _) => Self::ENTERED_PERMANENTS,
                        ("PermanentEnteredThisTurn", predicate) => {
                            if *predicate == *LAND_PREDICATE {
                                Player::LandEntered.bit(ThisTurn)
                            } else {
                                Self::ENTERED_PERMANENTS
                            }
                        }
                        (
                            "from_battlefield_this_turn" | "put_into_graveyard_this_turn",
                            Value::Bool(true),
                        ) => Self::GRAVEYARD_ARRIVAL,
                        // Credit keyword statics for reads in their Rust-built play terms.
                        // `keyword_play_permissions_read_no_hidden_history` checks these bits.
                        ("discarded_this_turn", Value::Bool(true)) | ("Mayhem", _) => {
                            Self::DISCARDED
                        }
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
                const DAYBOUND: &str = Keyword::Daybound.name();
                const NIGHTBOUND: &str = Keyword::Nightbound.name();
                self.0 |= match variant.as_str() {
                    "CreatureDamagedByThis" => Self::DAMAGE_PAIRS,
                    "DamagedBySourceInCombat" => Self::COMBAT_HITS,
                    "CreaturesAttackedThisTurn" => Self::ATTACKS,
                    "SourceDealtCombatDamage" => Self::SOURCE_COMBAT_DAMAGE,
                    "ManaSpent" | "ColorsSpent" | "ColorsSpentToCast" => Self::MANA_SPENT,
                    "BentAllFourThisTurn" => Player::Bent.bit(ThisTurn),
                    "FirstCoinFlipWins" => Player::FlippedCoin.bit(ThisTurn),
                    "ReuseExhaustOnceEachTurn" => Player::ExhaustActivations.bit(ThisTurn),
                    DAYBOUND | NIGHTBOUND => Player::SpellsCast.bit(LastTurn),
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
    let mut catalog = Vec::with_capacity(pack.len());
    for definition in pack.definitions() {
        let mut children = Vec::new();
        catalog.push(HistoryReads::scan(definition, |field, name| {
            children.push(match field {
                "token_name" => pack.token_id(name),
                "emblem_key" => pack.emblem_id(name),
                _ => pack.definition_id(name),
            });
        }));
        dependencies.push(children);
    }

    // Definitions may create each other. Propagate until no row gains a bit.
    loop {
        let mut changed = false;
        for (id, children) in dependencies.iter().enumerate() {
            let mut reads = catalog[id];
            for &child in children {
                reads.include(child.map_or(HistoryReads::ALL, |id| catalog[id.0 as usize]));
            }
            changed |= reads != catalog[id];
            catalog[id] = reads;
        }
        if !changed {
            return catalog;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;
    use crate::state::ability::Condition;

    #[test]
    fn catalog_history_readers() {
        use HistoryTurn::{LastTurn, ThisTurn};
        use PlayerHistoryFact as Player;

        // A new reader variant needs a catalog witness for the fact it reads.
        let cases = [
            (HistoryReads::FIRST_TAP, "msh.captain_america_living_legend"),
            (HistoryReads::DAMAGE_TAKEN, "fin.qutrub_forayer"),
            (HistoryReads::DAMAGE_DEALT, "msh.red_guardian_super_soldier"),
            (HistoryReads::COUNTERS_PUT, "msh.kid_loki"),
            (HistoryReads::ATTACKS, "khm.varragoth_bloodsky_sire"),
            (HistoryReads::ENTRY, "fra.gallia_the_merrymaker"),
            (HistoryReads::DAMAGE_PAIRS, "dka.predator_ooze"),
            (HistoryReads::COMBAT_HITS, "fin.blitzball"),
            (HistoryReads::CREWED, "fin.balthier_and_fran"),
            (
                HistoryReads::GRAVEYARD_ARRIVAL,
                "msh.night_nurse_healer_of_heroes",
            ),
            (
                HistoryReads::SOURCE_COMBAT_DAMAGE,
                "fra.ruric_thar_magecrusher",
            ),
            (HistoryReads::SOURCE_COUNTERS_PUT, "sos.fractal_tender"),
            (
                HistoryReads::ENTERED_PERMANENTS,
                "msh.iron_man_master_of_machines",
            ),
            (HistoryReads::DISCARDED, "spm.spider_islanders"),
            (HistoryReads::DISCARDED, "spm.norman_osborn"),
            (HistoryReads::MANA_SPENT, "tle.toph_greatest_earthbender"),
            (HistoryReads::MANA_SPENT, "tle.uncle_s_musings"),
            (HistoryReads::MANA_SPENT, "fin.the_emperor_of_palamecia"),
            (HistoryReads::MANA_SPENT, "sos.magmablood_archaic"),
        ];
        let pack = default_content_pack();
        for (fact, key) in cases {
            let (id, definition) = pack
                .definition_entries()
                .find(|(_, row)| row.key == key)
                .unwrap_or_else(|| panic!("missing catalog witness {key}"));
            let reads = HistoryReads::definition(id);
            assert_ne!(reads, HistoryReads::ALL, "{key} fell back to all reads");
            assert!(reads.reads(fact), "{key} is missing history bit {fact:#x}");
            if fact == HistoryReads::MANA_SPENT {
                assert!(
                    HistoryReads::program(definition).reads(fact),
                    "{key}'s own rules should read mana spent"
                );
            }
        }
        for (id, definition) in pack.definition_entries() {
            if crate::cards::content_pack::spent_mana_read(id).is_some() {
                assert!(
                    HistoryReads::program(definition).reads(HistoryReads::MANA_SPENT),
                    "{}'s payment receipt read is missing from HistoryReads",
                    definition.key
                );
            }
        }

        // Scan the printed definition too, so a linked definition cannot
        // supply a bit when this card's own reader stops being recognized.
        let player_cases = [
            // TurnHistory
            ("Whiplash Wordsmith", Player::NoncombatDamageTaken, ThisTurn),
            ("Command the Stage", Player::NoncombatDamageTaken, LastTurn),
            // Draws, Casts and GainsLife with an ordinal
            ("Astrologian's Planisphere", Player::CardsDrawn, ThisTurn),
            ("Emeritus of Conflict", Player::SpellsCast, ThisTurn),
            ("Vanguard Seraph", Player::LifeGains, ThisTurn),
            // Expend and CastThisTurn
            ("Bakersbane Duo", Player::ManaSpentCasting, ThisTurn),
            ("Radagast of Rhosgobel", Player::SpellsCast, ThisTurn),
            // WarpedThisTurn and both branches of PermanentLeftThisTurn
            ("Plasma Bolt", Player::Warped, ThisTurn),
            ("Plasma Bolt", Player::NonlandPermanentsLeft, ThisTurn),
            ("Fatal Push", Player::PermanentsLeft, ThisTurn),
            // PerformedThisTurn has no printed Search, Proliferate, Discard
            // or bending reader. Performs triggers read the current event.
            ("Surveillance Phantasm", Player::Scried, ThisTurn),
            ("Surveillance Phantasm", Player::Surveilled, ThisTurn),
            // FirstOfTurn
            ("Genji Glove", Player::CombatPhases, ThisTurn),
            ("Y'shtola Rhul", Player::EndSteps, ThisTurn),
            // SetDayNight, Daybound and Nightbound
            ("Into the Night", Player::SpellsCast, LastTurn),
            ("Fearful Villager", Player::SpellsCast, LastTurn),
            ("Fearsome Werewolf", Player::SpellsCast, LastTurn),
            // BentAllFourThisTurn, FirstCoinFlipWins and ReuseExhaustOnceEachTurn
            ("Avatar Aang", Player::Bent, ThisTurn),
            ("Edgar, King of Figaro", Player::FlippedCoin, ThisTurn),
            ("Elvish Refueler", Player::ExhaustActivations, ThisTurn),
            // Unfiltered AttackedThisTurn, land PermanentEnteredThisTurn,
            // and an ordinal Attacks with TotalPowerAtLeast
            ("Storm Fleet Spy", Player::Attacked, ThisTurn),
            ("Earth Rumble Wrestlers", Player::LandEntered, ThisTurn),
            ("Desert Were-Worm", Player::MaxAttackBatchPower, ThisTurn),
        ];
        for (name, fact, turn) in player_cases {
            let id = pack
                .definition_id(name)
                .unwrap_or_else(|| panic!("missing catalog witness {name}"));
            let other_turn = match turn {
                ThisTurn => LastTurn,
                LastTurn => ThisTurn,
            };
            for reads in [
                HistoryReads::program(pack.definition(id).unwrap()),
                HistoryReads::definition(id),
            ] {
                assert!(
                    reads.reads_player(fact, turn),
                    "{name} is missing history bit {:#x}",
                    fact.bit(turn)
                );
                assert!(
                    !reads.reads_player(fact, other_turn),
                    "{name} also reads history bit {:#x}",
                    fact.bit(other_turn),
                );
            }
        }
        let forest = pack.definition_id("Forest").unwrap();
        assert_eq!(HistoryReads::definition(forest), HistoryReads::default());
    }

    #[test]
    fn keyword_play_permissions_read_no_hidden_history() {
        let mut saw_history_read = false;
        for definition in default_content_pack().definitions() {
            let printed = &definition.printed;
            let statics = printed.statics.iter().chain(
                printed
                    .inset
                    .iter()
                    .flat_map(|inset| &inset.characteristics().statics),
            );
            for ability in statics {
                let Some((Cow::Owned(play), _)) = ability.play_permission() else {
                    continue;
                };
                let built = HistoryReads::program(&play);
                let named = HistoryReads::program(ability);
                let missing = built.0 & !named.0;
                assert_eq!(
                    missing, 0,
                    "{}: {ability:?} is missing history bits {missing:#x}",
                    definition.key,
                );
                saw_history_read |= built != HistoryReads::default();
            }
        }
        assert!(saw_history_read, "no keyword play permission read history");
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
