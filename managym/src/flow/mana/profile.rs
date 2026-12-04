//! Board facts that determine whether a frozen payment model is sufficient.

use super::*;
use crate::flow::layers::{
    mana_ability_reads, payment_replacement_reads, static_reads, StateReads,
};
use crate::state::card::{Keyword, StaticAbility};
use crate::state::{effect::Modification, predicate::CardPredicate};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::flow) struct BoardArithmeticProfile {
    pub(super) triggers: bool,
    pub(super) stateful_triggers: bool,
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
            triggers: !view.triggered_mana_abilities.is_empty(),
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
            if ability.is_mana_ability() {
                profile.stateful_abilities |= ability_reads_board(ability);
                profile.reads.merge(mana_ability_reads(ability));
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

    pub(in crate::flow) fn for_static(ability: &StaticAbility) -> Option<Self> {
        use StaticAbility::*;

        let mut profile = Self::default();
        match ability {
            Continuous(effect) => {
                for modification in &effect.modifications {
                    profile.add_static_modification(modification);
                }
            }
            ControllerHas(modification) => profile.add_static_modification(modification),
            KeywordGrant(grant) => profile.writes_non_pt = grant.keywords.has(Keyword::Haste),
            PlayersCantGainLife => profile.life_replacements = true,
            ReuseExhaustOnceEachTurn
            | HasChosenCreatureType
            | GrantsAnyColorManaAbility(_)
            | HasActivatedAbilitiesOfExiled(_)
            | ActivatedAbilitiesCostLess { .. }
            | AttachedHas(_)
            | AttachedSetsCharacteristics(_)
            | TypeGrant(_)
            | SetsLandType(_)
            | StateBasedActionDoesntApply { .. } => profile.writes_non_pt = true,
            // Cast prices and permissions are settled before the first mana
            // payment. Combat, untap and ordinary triggers wait for priority.
            BeginOnBattlefield
            | AnyNumberInDeck
            | HexproofFrom(_)
            | Protection(_)
            | SpellsCantBeCountered(_)
            | GraveyardSpellsHaveFlashback
            | CastFromHandWithoutManaCost { .. }
            | CastSpellsAsThoughFlash(_)
            | CantBeBlockedIf(_)
            | CantAttackOrBlockUnlessYouControlAnother(_)
            | BlockRestriction(_)
            | SpellsCostLess(_)
            | SpellsCostMore { .. }
            | Prohibit { .. }
            | CantBeCountered
            | CostsLess { .. }
            | FlashIf(_)
            | Flashback { .. }
            | CastFromGraveyardRemovingCounters(_)
            | Foretell(_)
            | NoMaximumHandSize
            | OpponentsCastOnlyFromHand
            | AdditionalLandPlayEachPlayer
            | AdditionalLandPlay
            | CantLoseAndOpponentsCantWin
            | Ward(_)
            | LookAtLibraryTop
            | RevealLibraryTop
            | OpponentsRevealHands
            | CantCast { .. }
            | LoyaltyAbilitiesCostAdditional(_)
            | CastFromLibraryTop { .. }
            | PlayExiledWithSource
            | SpendAnyManaToCast(_)
            | PlayGraveyardByPermanentType
            | PlayExiledWithCounter(_)
            | CostsLessIfTargets(_)
            | Restriction(_)
            | CombatRule { .. }
            | SuppressEntersTriggers(_)
            | EntersTapped { .. }
            | TriggersAdditionalTime(_)
            | TriggeredGrant(_)
            | SpellsCostLessMana(_)
            | SpellsFromOutsideHandCostLess(_)
            | UntapsDuringOtherUntapSteps
            | SpellsHave { .. }
            | Disturb(_) => return None,
        }
        profile.reads = static_reads(ability);
        Some(profile)
    }

    pub(in crate::flow) fn payment_reads(ability: &StaticAbility) -> StateReads {
        Self::for_static(ability).map_or_else(StateReads::default, |profile| profile.reads)
    }

    fn add_static_modification<N>(&mut self, modification: &Modification<N>) {
        use Modification::*;

        match modification {
            AddKeywords(keywords) | LoseKeywords(keywords) => {
                self.writes_non_pt |= keywords.has(Keyword::Haste);
            }
            LifeTotalCantChange => self.life_replacements = true,
            DamageCantBePrevented | ProtectionFromEverything | PreventCombatDamage => {
                self.damage_replacements = true;
            }
            ExileIfWouldDie | ExileIfWouldLeave => self.counter_or_zone_replacements = true,
            Copy(_)
            | StateBasedActionDoesntApply(_)
            | SetName(_)
            | SetCreatureTypes(_)
            | AddTypes(_)
            | SetTypes { .. }
            | SetColors(_)
            | AddColors(_)
            | GrantActivated(_)
            | GrantStatic(_)
            | AddSubtypes(_)
            | BecomeCreature
            | Nonlegendary
            | LoseAllAbilities
            | LoseNonManaAbilities
            | CantActivateAbilities
            | PhasedOut
            | Control
            | HasAbilitiesOfSource
            | AllCreatureTypes => self.writes_non_pt = true,
            GrantTriggered(_)
            | SwitchPt
            | Firebending(_)
            | SetBasePt { .. }
            | ModifyPt { .. }
            | CantBeBlocked
            | CantBlock
            | DoesntUntap
            | Saddled
            | MustBeBlockedByAllAble
            | MustBeBlocked
            | KeepUnspentMana(_)
            | NoMaximumHandSize
            | ModifyMaxHandSize(_)
            | AdditionalLandPlay
            | LoyaltyAtInstantSpeed(_)
            | NextCreatureCastFlash
            | CantBeCountered
            | SkipsCombatPhasesNextTurn
            | Hexproof
            | ModeChosen { .. }
            | MultiplyTokens(_) => {}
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
            ReplacementEffect::ModifyDamage { .. } => {
                self.damage_replacements = true;
                self.reads.merge(payment_replacement_reads(replacement));
            }
            ReplacementEffect::ModifyLifeGain { .. } => self.life_replacements = true,
            ReplacementEffect::ExileIfWouldDie { .. }
            | ReplacementEffect::GraveyardInstead { .. }
            | ReplacementEffect::ModifyCounters { .. } => self.counter_or_zone_replacements = true,
            ReplacementEffect::AsEntersChoose { .. }
            | ReplacementEffect::AdventureExile
            | ReplacementEffect::DiscardedInstead { .. }
            | ReplacementEffect::DrawInstead { .. }
            | ReplacementEffect::EntersPrepared
            | ReplacementEffect::PreventCombatDamage
            | ReplacementEffect::EntersTapped
            | ReplacementEffect::EntersTappedUnless(_)
            | ReplacementEffect::EntersWithCounters { .. }
            | ReplacementEffect::UnspentManaBecomesRed
            | ReplacementEffect::MultiplyTokens { .. }
            | ReplacementEffect::ReplaceTokenCreation { .. }
            | ReplacementEffect::EntersAsCopy { .. } => {}
        }
    }

    pub(in crate::flow) fn add_effect(&mut self, modification: &Modification) {
        self.counter_or_zone_replacements |= matches!(
            modification,
            Modification::ExileIfWouldDie | Modification::ExileIfWouldLeave
        );
    }

    pub(in crate::flow) fn merge(&mut self, other: Self) {
        self.triggers |= other.triggers;
        self.stateful_triggers |= other.stateful_triggers;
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

    pub(super) fn activation_mutates(self, facts: ActivationFacts, help: Help) -> bool {
        facts.exhaust_closes_reuse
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
        || ability.cost_reduction_per.is_some()
        || ability.reduce_by_source_power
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
