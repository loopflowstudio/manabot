//! Board facts that determine whether a frozen payment model is sufficient.

use super::*;
use crate::flow::layers::{mana_ability_reads, ReadSet, StateReads};
use crate::state::card::{DamageTransform, Keyword, StaticAbility};
use crate::state::{
    cost_modification::{ActivatedKind, CostChange, CostSubject},
    effect::Modification,
    predicate::CardPredicate,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::flow) struct BoardArithmeticProfile {
    pub(super) stateful_triggers: bool,
    pub(super) mana_multipliers: bool,
    pub(super) writes_non_pt: bool,
    stateful_abilities: bool,
    damage_replacements: bool,
    life_replacements: bool,
    counter_or_zone_replacements: bool,
    pub(in crate::flow) reads: StateReads,
}

impl BoardArithmeticProfile {
    pub(in crate::flow) fn of(view: &Characteristics, replacements: &[ReplacementEffect]) -> Self {
        let mut profile = Self {
            stateful_triggers: view.triggered_mana_abilities.iter().any(|trigger| {
                trigger.predicate
                    != (CardPredicate {
                        card_type: trigger.predicate.card_type,
                        ..Default::default()
                    })
            }),
            ..Default::default()
        };
        for ability in &view.activated_abilities {
            if let Some(reads) = mana_ability_reads(ability) {
                profile.stateful_abilities |= ability_reads_board(ability);
                profile.reads.merge(reads);
            }
        }
        for ability in &view.static_abilities {
            profile.add_static(ability);
        }
        for replacement in replacements {
            profile.add_replacement(replacement);
        }
        profile
    }

    pub(in crate::flow) fn add_static(&mut self, ability: &StaticAbility) {
        if let Some(profile) = Self::for_static(ability) {
            self.merge(profile);
        }
    }

    fn for_static(ability: &StaticAbility) -> Option<Self> {
        use StaticAbility::*;

        let mut profile = Self::default();
        let mut reads = ReadSet::default();
        match ability {
            Continuous(effect) => {
                reads.scope(&effect.scope, effect.condition.as_ref());
                for modification in &effect.modifications {
                    reads.modification(modification);
                    profile.add_static_modification(modification);
                }
            }
            PlayerHas { modification, .. } => profile.add_static_modification(modification),
            KeywordGrant(grant) => {
                reads.scope(&grant.scope, grant.condition.as_ref());
                profile.writes_non_pt = grant.keywords.has(Keyword::Haste);
            }
            TypeGrant(grant) => {
                reads.scope(&grant.scope, grant.condition.as_ref());
                profile.writes_non_pt = true;
            }
            SetsLandType(set) => {
                reads.predicate(&set.predicate);
                reads.condition(&set.condition);
                profile.writes_non_pt = true;
            }
            GrantsAnyColorManaAbility(predicate) => {
                reads.predicate(predicate);
                profile.writes_non_pt = true;
            }
            CostModification(modifier) => {
                let never_mana = |kind: &Option<ActivatedKind>| {
                    matches!(kind, Some(ActivatedKind::Equip | ActivatedKind::PowerUp))
                };
                let (source, keyword) = match &modifier.subject {
                    CostSubject::Activated {
                        source, ability, ..
                    } => (Some(source), never_mana(ability)),
                    CostSubject::ThisActivated { ability } => (None, never_mana(ability)),
                    CostSubject::This | CostSubject::Spells { .. } => return None,
                };
                if matches!(modifier.change, CostChange::Loyalty(_)) {
                    return None;
                }
                // Equip and power-up are never mana abilities, so no payment
                // step reads their price; exhaust abilities can be.
                if !keyword {
                    if let Some(source) = source {
                        reads.predicate(source);
                    }
                    reads.cost_modification(modifier);
                }
                profile.writes_non_pt = true;
            }
            HasActivatedAbilitiesOf { predicate, .. } => {
                reads.inherited_abilities(predicate);
                profile.writes_non_pt = true;
            }
            AttachedHas(ability) => {
                reads.state = mana_ability_reads(ability).unwrap_or_default();
                profile.writes_non_pt = true;
            }
            ReuseExhaustOnceEachTurn
            | ExtraPowerUpActivation
            | ActivateAbilitiesAsThoughHaste(_)
            | FirstCoinFlipWins
            | HasChosenCreatureType
            | HasChosenBasicLandType
            | PayLifeForMana { .. }
            | AttachedSetsCharacteristics(_) => {
                profile.writes_non_pt = true;
            }
            // Cast prices and permissions are settled before the first mana
            // payment. Combat, untap and ordinary triggers wait for priority.
            BeginOnBattlefield
            | AnyNumberInDeck
            | HexproofFrom(_)
            | Protection(_)
            | SpellsCantBeCountered(_)
            | PlayPermission(_)
            | CastSpellsAsThoughFlash { .. }
            | BlockRestriction(_)
            | CantBeCountered
            | FlashIf(_)
            | CastOnlyIf(_)
            | Foretell(_)
            | SkipStep(_)
            | Ward(_)
            | Vanishing(_)
            | LookAtLibraryTop
            | RevealLibraryTop
            | OpponentsRevealHands
            | SpendAnyManaToCast(_)
            | Restriction(_)
            | CombatRule { .. }
            | AttackTax { .. }
            | SuppressEntersTriggers(_)
            | KeepMarkedDamage
            | TriggersAdditionalTime(_)
            | TriggeredGrant(_)
            | UntapsDuringOtherUntapSteps
            | SpellsHave { .. } => return None,
        }
        profile.reads = reads.state;
        Some(profile)
    }

    pub(in crate::flow) fn payment_reads(ability: &StaticAbility) -> Option<StateReads> {
        Self::for_static(ability).map(|profile| profile.reads)
    }

    fn add_static_modification<N>(&mut self, modification: &Modification<N>) {
        use Modification::*;

        match modification {
            AddKeywords(keywords) | LoseKeywords(keywords) => {
                self.writes_non_pt |= keywords.has(Keyword::Haste);
            }
            LifeTotalCantChange | CantGainLife => self.life_replacements = true,
            CantActivatePowerUp => {}
            DamageCantBePrevented | ProtectionFromEverything | ProtectionFromOpponents => {
                self.damage_replacements = true;
            }
            ExileIfWouldLeave => self.counter_or_zone_replacements = true,
            Replacement(effect) => self.add_replacement(effect),
            Restriction(kind) => {
                use crate::state::card::Restriction::*;

                self.writes_non_pt |=
                    matches!(kind, CantActivateAbilities | CantActivateNonmanaAbilities);
            }
            Copy(_)
            | StateBasedActionDoesntApply(_)
            | SetName(_)
            | SetCreatureTypes(_)
            | AddTypes(_)
            | SetTypes { .. }
            | SetColors(_)
            | AddColors(_)
            | SetChosenColor
            | GrantActivated(_)
            | GrantStatic(_)
            | AddSubtypes(_)
            | LoseLandTypes
            | BecomeCreature
            | Nonlegendary
            | Legendary
            | LoseAllAbilities
            | LoseNonManaAbilities
            | PhasedOut
            | Control
            | HasAbilitiesOfSource
            | AllCreatureTypes => self.writes_non_pt = true,
            GrantTriggered(_)
            | SwitchPt
            | Firebending(_)
            | SetBasePt { .. }
            | ModifyPt { .. }
            | Saddled
            | Prepared
            | Harnessed
            | ClassLevel(_)
            | Suspected
            | KeepUnspentMana(_)
            | MaxHandSize(_)
            | NothingCanBeCountered
            | EachCreatureAttacksAndAvoidsController
            | AdditionalLandPlay
            | LoyaltyAtInstantSpeed(_)
            | NextCreatureCastFlash
            | SpellCost(_)
            | NextSpellCost(_)
            | NextSpellFree(_)
            | CombatRule(_)
            | CantBeBlockedBy(_)
            | CantCast(_)
            | CastOnlyFromHand
            | CantCastOrActivateNonmana
            | CantLoseAndOpponentsCantWin
            | SkipsCombatPhasesNextTurn
            | Hexproof
            | ModeChosen { .. } => {}
        }
    }

    /// The shortcut callers also rule out mana abilities that read board
    /// characteristics. Ordinary P/T and keyword effects leave their taps fixed.
    pub(super) fn static_allows_independent_taps(ability: &StaticAbility) -> bool {
        let profile = Self::for_static(ability).unwrap_or_default();
        !profile.writes_non_pt
            && !profile.damage_replacements
            && !profile.life_replacements
            && !profile.counter_or_zone_replacements
    }

    pub(in crate::flow) fn add_replacement(&mut self, replacement: &ReplacementEffect) {
        match replacement {
            ReplacementEffect::ModifyDamage {
                source,
                recipient,
                transform,
                ..
            } => {
                self.damage_replacements = true;
                let mut reads = ReadSet::default();
                for predicate in source
                    .predicate()
                    .into_iter()
                    .chain(recipient.permanent_predicate())
                {
                    reads.predicate(predicate);
                }
                if let DamageTransform::Add(value) = transform {
                    reads.value(value);
                }
                self.reads.merge(reads.state);
            }
            ReplacementEffect::MultiplyTappedMana { predicate, .. } => {
                self.mana_multipliers = true;
                self.stateful_triggers |= *predicate
                    != (CardPredicate {
                        card_type: predicate.card_type,
                        ..Default::default()
                    });
            }
            ReplacementEffect::ModifyLifeGain { .. } => self.life_replacements = true,
            ReplacementEffect::ExileIfWouldDie { .. }
            | ReplacementEffect::GraveyardInstead { .. }
            | ReplacementEffect::ModifyCounters { .. } => self.counter_or_zone_replacements = true,
            ReplacementEffect::AsEntersChoose { .. }
            | ReplacementEffect::AdventureExile
            | ReplacementEffect::DiscardedInstead { .. }
            | ReplacementEffect::DrawInstead { .. }
            | ReplacementEffect::ModifyMill { .. }
            | ReplacementEffect::SkipExtraTurn { .. }
            | ReplacementEffect::ConniveInstead { .. }
            | ReplacementEffect::EntersPrepared
            | ReplacementEffect::EntersTapped { .. }
            | ReplacementEffect::EntersUntapped { .. }
            | ReplacementEffect::EntersTappedUnless(_)
            | ReplacementEffect::Riot { .. }
            | ReplacementEffect::EntersWithCounters { .. }
            | ReplacementEffect::UnspentManaBecomesRed
            | ReplacementEffect::AsTransforms(_)
            | ReplacementEffect::MultiplyTokens { .. }
            | ReplacementEffect::AddTokens { .. }
            | ReplacementEffect::ReplaceTokenCreation { .. }
            | ReplacementEffect::EntersAsCopy { .. } => {}
        }
    }

    pub(in crate::flow) fn add_effect(&mut self, modification: &Modification) {
        match modification {
            Modification::Replacement(effect) => self.add_replacement(effect),
            Modification::ExileIfWouldLeave => self.counter_or_zone_replacements = true,
            _ => {}
        }
    }

    pub(in crate::flow) fn merge(&mut self, other: Self) {
        self.stateful_triggers |= other.stateful_triggers;
        self.mana_multipliers |= other.mana_multipliers;
        self.writes_non_pt |= other.writes_non_pt;
        self.stateful_abilities |= other.stateful_abilities;
        self.damage_replacements |= other.damage_replacements;
        self.life_replacements |= other.life_replacements;
        self.counter_or_zone_replacements |= other.counter_or_zone_replacements;
        self.reads.merge(other.reads);
    }

    pub(super) fn stateful_tap(self) -> bool {
        self.reads.tapped || self.reads.mana
    }

    pub(super) fn sensitive_tap(self) -> bool {
        self.stateful_triggers || self.writes_non_pt
    }

    pub(super) fn stateful_delve(self) -> bool {
        self.reads.graveyard.any
    }

    /// The profile covers every layered mana ability before output and cost finalization.
    pub(super) fn mana_ability_reads_board(&self, raw: &ActivatedAbilityDefinition) -> bool {
        let reads = self.stateful_abilities && ability_reads_board(raw);
        debug_assert_eq!(reads, ability_reads_board(raw));
        reads
    }

    pub(super) fn activation_mutates(self, facts: ActivationFacts, help: Help) -> bool {
        facts.exhaust_closes_reuse
            || facts.funded_tap_cost
            || facts.counters
            || facts.unverified_suffix
            || facts.life
                && (self.reads.life
                    || self.reads.history
                    || self.stateful_triggers
                    || self.damage_replacements
                    || self.life_replacements)
            || facts.sacrifices
                && (facts.rule_source
                    || self.stateful_abilities
                    || self.reads.graveyard.any
                    || self.sensitive_tap()
                    || self.counter_or_zone_replacements
                    || help.delve.is_some())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ActivationFacts {
    /// A chosen tap must survive the nested activations that fund its fee.
    pub(super) funded_tap_cost: bool,
    /// This payment step can make previously used exhaust abilities unavailable.
    pub(super) exhaust_closes_reuse: bool,
    pub(super) counters: bool,
    pub(super) life: bool,
    pub(super) sacrifices: bool,
    pub(super) rule_source: bool,
    pub(super) unverified_suffix: bool,
    pub(super) reads: bool,
}

/// Read the original definition before dynamic output is priced on this board.
pub(super) fn ability_reads_board(ability: &ActivatedAbilityDefinition) -> bool {
    ability.has_dynamic_mana_output()
        || ability.restrictions.condition.is_some()
        || ability.tap_cost().is_some()
        || ability.sacrifice().is_some()
        || !ability.cost_modifications.is_empty()
}

impl Game {
    pub(super) fn supplies_payment_rules(&self, object: ObjectId, view: &Characteristics) -> bool {
        !view.static_abilities.is_empty()
            || !view.triggered_mana_abilities.is_empty()
            || !self.state[object].replacement_effects.is_empty()
            || self
                .state
                .exile_links
                .iter()
                .any(|link| link.source == object)
    }
}

/// Exhaust abilities can be mana abilities (Loot, the Pathfinder), so their
/// cost reductions are payment reads; equip never is.
#[cfg(test)]
#[test]
fn exhaust_cost_modification_is_a_payment_read_but_equip_is_not() {
    use crate::state::cost_modification::CostModification;
    let reducing = |ability| {
        StaticAbility::from(CostModification::reduce(
            CostSubject::Activated {
                source: CardPredicate {
                    tapped: true,
                    ..Default::default()
                },
                ability: Some(ability),
                other: true,
            },
            2,
        ))
    };
    let exhaust = BoardArithmeticProfile::payment_reads(&reducing(ActivatedKind::Exhaust))
        .expect("exhaust reductions are tracked");
    let equip = BoardArithmeticProfile::payment_reads(&reducing(ActivatedKind::Equip))
        .expect("equip reductions are tracked");
    assert_ne!(exhaust, equip, "exhaust reads its source predicate");
}

#[cfg(test)]
#[test]
fn catalog_payment_rules_report_graveyard_and_exile_reads() {
    fn mentions_zone(value: &serde_json::Value) -> bool {
        use serde_json::Value;
        match value {
            Value::String(value) => matches!(value.as_str(), "Graveyard" | "Exile"),
            Value::Array(values) => values.iter().any(mentions_zone),
            Value::Object(fields) => fields.iter().any(|(key, value)| {
                // A granted trigger resolves later; it is not read while paying.
                if key == "GrantTriggered" {
                    return false;
                }
                // A spend restriction constrains mana later; paying never reads the zone.
                if key == "restriction" {
                    return false;
                }
                if let ("Move", Value::Object(movement)) = (key.as_str(), value) {
                    // A destination is a write. Selectors may still read zones.
                    return movement
                        .iter()
                        .any(|(field, value)| field != "to" && mentions_zone(value));
                }
                matches!(key.as_str(), "Graveyard" | "Exile" | "AnyGraveyardAtLeast")
                    || mentions_zone(value)
            }),
            _ => false,
        }
    }

    fn check(
        name: &str,
        ability: &impl serde::Serialize,
        reads: Option<StateReads>,
        missed: &mut Vec<String>,
    ) {
        if reads.is_some_and(|reads| !reads.graveyard.any) {
            let definition = serde_json::to_value(ability).unwrap();
            if mentions_zone(&definition) {
                missed.push(format!("{name}: {definition}"));
            }
        }
    }

    let mut missed = Vec::new();
    for row in crate::cards::content_pack::default_content_pack().definitions() {
        for printing in std::iter::once(row.printed.as_ref()).chain(
            row.inset
                .iter()
                .map(|inset| inset.characteristics().as_ref()),
        ) {
            for ability in &printing.statics {
                let reads = BoardArithmeticProfile::payment_reads(ability);
                check(&printing.name, ability, reads, &mut missed);
            }
            for ability in &printing.activated_abilities {
                check(
                    &printing.name,
                    ability,
                    mana_ability_reads(ability),
                    &mut missed,
                );
            }
        }
    }
    assert!(
        missed.is_empty(),
        "untracked payment reads:\n{}",
        missed.join("\n")
    );
}
