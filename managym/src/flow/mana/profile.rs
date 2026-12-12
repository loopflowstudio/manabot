//! Board facts that determine whether a frozen payment model is sufficient.

use super::*;
use crate::flow::history_reads::HistoryReads;
use crate::flow::layers::{mana_ability_read_set, ReadSet, StateReads};
use crate::state::card::{DamageTransform, Keyword, Keywords, StaticAbility};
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
    /// A mana ability reads more of the board than [`OutputRead`] names.
    untracked_abilities: bool,
    damage_replacements: bool,
    life_replacements: bool,
    counter_or_zone_replacements: bool,
    /// A functioning printed skip replacement may exist (CR 614.10). Not a
    /// payment fact: this walk already sees every printed replacement, so step
    /// transitions need no battlefield scan of their own.
    pub(in crate::flow) skip_replacements: bool,
    /// A payment rule (mana ability, triggered mana, replacement or static)
    /// inspects keywords or abilities.
    reads_keywords: bool,
    reads: StateReads,
    /// Reads of statics that only add or remove payment-inert keywords. A
    /// tap that changes their output matters only when `reads_keywords`.
    keyword_reads: StateReads,
}

/// Keywords no payment step consults except through a keyword or ability
/// predicate: combat, evasion, targeting and destruction rules. Mana
/// abilities never target (CR 605.1a) and sacrifice ignores indestructible.
pub(in crate::flow) fn keywords_payment_inert(keywords: Keywords) -> bool {
    use Keyword::*;
    keywords.iter().all(|keyword| {
        matches!(
            keyword,
            Flying
                | Reach
                | Vigilance
                | Trample
                | FirstStrike
                | DoubleStrike
                | Defender
                | Menace
                | Hexproof
                | Shroud
                | Indestructible
        )
    })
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
        for trigger in &view.triggered_mana_abilities {
            let mut reads = ReadSet::default();
            reads.predicate(&trigger.predicate);
            profile.reads_keywords |= reads.reads_keywords();
        }
        for ability in &view.activated_abilities {
            if let Some(reads) = mana_ability_read_set(ability) {
                let reads_board = ability_reads_board(ability);
                profile.stateful_abilities |= reads_board;
                profile.untracked_abilities |= reads_board && output_read(ability).is_none();
                profile.reads_keywords |= reads.reads_keywords();
                profile.reads.merge(reads.state);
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
        let mut inert_keywords = false;
        match ability {
            Continuous(effect) => {
                reads.scope(&effect.scope, effect.condition.as_ref());
                inert_keywords = !effect.modifications.is_empty();
                for modification in &effect.modifications {
                    reads.modification(modification);
                    profile.add_static_modification(modification);
                    inert_keywords &= matches!(
                        modification,
                        Modification::AddKeywords(keywords) | Modification::LoseKeywords(keywords)
                            if keywords_payment_inert(*keywords)
                    );
                }
            }
            PlayerHas { modification, .. } => profile.add_static_modification(modification),
            KeywordGrant(grant) => {
                reads.scope(&grant.scope, grant.condition.as_ref());
                profile.writes_non_pt = grant.keywords.has(Keyword::Haste);
                inert_keywords = keywords_payment_inert(grant.keywords);
            }
            TypeGrant(grant) => {
                reads.scope(&grant.scope, grant.condition.as_ref());
                profile.writes_non_pt = true;
            }
            SetsLandType(set) => {
                reads.predicate(&set.predicate);
                if let Some(condition) = &set.condition {
                    reads.condition(condition);
                }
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
                reads = mana_ability_read_set(ability).unwrap_or_default();
                profile.writes_non_pt = true;
            }
            ActivateAbilitiesAsThoughHaste(_)
            | HasChosenCreatureType
            | HasChosenBasicLandType
            | AttachedSetsCharacteristics(_) => {
                profile.writes_non_pt = true;
            }
            // Cast prices and permissions are settled before the first mana
            // payment. Combat, untap and ordinary triggers wait for priority.
            BeginOnBattlefield
            | BeginOnBattlefieldWith { .. }
            | AnyNumberInDeck
            | HexproofFrom(_)
            | AbilitiesCantTarget(_)
            | Protection(_)
            | Landwalk(_)
            | SpellsCantBeCountered(_)
            | PlayPermission(_)
            | CastSpellsAsThoughFlash { .. }
            | BlockRestriction(_)
            | CantBeCountered
            | CantBeCopied
            | FlashIf(_)
            | CastOnlyIf(_)
            | Foretell(_)
            | Morph(_)
            | Suspend { .. }
            | Ward(_)
            | Vanishing(_)
            | LookAtLibraryTop
            | RevealLibraryTop
            | Restriction(_)
            | CreatureRule { .. }
            | AttackTax { .. }
            | SuppressEntersTriggers(_)
            | KeepMarkedDamage
            | TriggersAdditionalTime(_)
            | TriggeredGrant(_)
            | UntapsDuringOtherUntapSteps
            | MayNotUntap
            | SpellsHaveAssist { .. }
            | SpellsHaveCasualty { .. }
            | SpellsHaveConspire { .. }
            | SpellsHaveAlternative { .. }
            | CardsInHandHaveMiracle { .. } => return None,
        }
        profile.reads_keywords |= reads.reads_keywords();
        if inert_keywords {
            profile.keyword_reads = reads.state;
        } else {
            profile.reads = reads.state;
        }
        Some(profile)
    }

    /// Every state read of the static, including keyword-only grants.
    pub(in crate::flow) fn payment_reads(ability: &StaticAbility) -> Option<StateReads> {
        Self::for_static(ability).map(|profile| {
            let mut reads = profile.reads;
            reads.merge(profile.keyword_reads);
            reads
        })
    }

    /// State that can change what a payment step sees. Valid on a finished
    /// board profile, see [`Self::finish`].
    pub(in crate::flow) fn reads(self) -> StateReads {
        debug_assert_eq!(
            self.keyword_reads,
            StateReads::default(),
            "unfinished profile"
        );
        self.reads
    }

    /// Close a board's profile over its layer pass's reads, split as payment
    /// and keyword-only. Keyword-only reads count once, here, when a payment
    /// rule reads keywords.
    pub(in crate::flow) fn finish(&mut self, reads: StateReads, keyword_reads: StateReads) {
        self.reads.merge(reads);
        self.keyword_reads.merge(keyword_reads);
        if self.reads_keywords {
            self.reads.merge(self.keyword_reads);
        }
        self.keyword_reads = StateReads::default();
    }

    /// Keep a layer-suppressed ability's zone and keyword dependencies: a
    /// payment step may restore it.
    pub(in crate::flow) fn keep_suppressed(&mut self, seed: Self) {
        self.reads_keywords |= seed.reads_keywords;
        self.reads.graveyard.merge(seed.reads.graveyard);
        self.keyword_reads
            .graveyard
            .merge(seed.keyword_reads.graveyard);
    }

    fn add_static_modification<N>(&mut self, modification: &Modification<N>) {
        use Modification::*;

        match modification {
            AddKeywords(keywords) | LoseKeywords(keywords) => {
                self.writes_non_pt |= keywords.has(Keyword::Haste);
            }
            LifeTotalCantChange | CantGainLife => self.life_replacements = true,
            FirstCoinFlipWins
            | ReuseExhaustOnceEachTurn
            | ExtraPowerUpActivation
            | PayLifeForMana(_) => self.writes_non_pt = true,
            CantActivatePowerUp | CantDraw => {}
            DamageCantBePrevented(_) => self.damage_replacements = true,
            // Protection prevents damage (CR 702.16e).
            GrantStatic(ability) if matches!(**ability, StaticAbility::Protection(_)) => {
                self.damage_replacements = true;
            }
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
            | RemoveTypes(_)
            | SetTypes { .. }
            | SetColors(_)
            | AddColors(_)
            | SetChosenColor
            | AddChosenColor
            | AddChosenCreatureType
            | GrantEmbalm
            | TriggersAdditionalTime
            | NoManaCost
            | GrantActivated(_)
            | GrantStatic(_)
            | AddSubtypes(_)
            | LoseLandTypes
            | BecomeCreature
            | Nonlegendary
            | Legendary
            | LoseAllAbilities
            | LoseNonManaAbilities
            | Control
            | HasAbilitiesOfSource
            | AllCreatureTypes => self.writes_non_pt = true,
            GrantTriggered(_)
            | SwitchPt
            | Firebending(_)
            | SetBasePt { .. }
            | ModifyPt { .. }
            | Saddled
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
            | NextSpellHasStorm(_)
            | CreatureRule(_)
            | BlockRestriction(_)
            | CantCast(_)
            | CantCastMoreThan { .. }
            | CastOnlyFromHand
            | CastOnlyAsSorcery
            | CantCastOrActivateNonmana
            | SeesOpponentsHands
            | SpendAnyManaToCast(_)
            | CantLoseAndOpponentsCantWin
            | DamageLifeFloor
            | Hexproof => {}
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
            ReplacementEffect::ActiveIf { active_if, effect } => {
                let mut reads = ReadSet::default();
                reads.condition(active_if);
                self.reads_keywords |= reads.reads_keywords();
                self.reads.merge(reads.state);
                self.add_replacement(effect);
            }
            ReplacementEffect::ExileInstead | ReplacementEffect::ExileOnResolve { .. } => {
                self.counter_or_zone_replacements = true;
            }
            ReplacementEffect::Skip { .. } => self.skip_replacements = true,
            // Destruction is no payment event.
            ReplacementEffect::Regenerate
            | ReplacementEffect::ShieldDestruction
            | ReplacementEffect::DestroyInstead { .. } => {}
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
                self.reads_keywords |= reads.reads_keywords();
                self.reads.merge(reads.state);
            }
            ReplacementEffect::MultiplyTappedMana { predicate, .. } => {
                let mut reads = ReadSet::default();
                reads.predicate(predicate);
                self.reads_keywords |= reads.reads_keywords();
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
            | ReplacementEffect::AsEntersMove { .. }
            | ReplacementEffect::DiscardedInstead { .. }
            | ReplacementEffect::DrawInstead { .. }
            | ReplacementEffect::ModifyMill { .. }
            | ReplacementEffect::ModifyDraw { .. }
            | ReplacementEffect::ConniveInstead { .. }
            | ReplacementEffect::EntersPrepared
            | ReplacementEffect::EntersTapped { .. }
            | ReplacementEffect::EntersAttacking { .. }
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
        if let Modification::Replacement(effect) = modification {
            self.add_replacement(effect);
        }
    }

    pub(in crate::flow) fn merge(&mut self, other: Self) {
        self.stateful_triggers |= other.stateful_triggers;
        self.mana_multipliers |= other.mana_multipliers;
        self.writes_non_pt |= other.writes_non_pt;
        self.stateful_abilities |= other.stateful_abilities;
        self.untracked_abilities |= other.untracked_abilities;
        self.damage_replacements |= other.damage_replacements;
        self.life_replacements |= other.life_replacements;
        self.counter_or_zone_replacements |= other.counter_or_zone_replacements;
        self.skip_replacements |= other.skip_replacements;
        self.reads_keywords |= other.reads_keywords;
        self.reads.merge(other.reads);
        self.keyword_reads.merge(other.keyword_reads);
    }

    pub(super) fn stateful_tap(self) -> bool {
        let reads = self.reads();
        reads.tapped || reads.mana
    }

    pub(super) fn sensitive_tap(self) -> bool {
        self.stateful_triggers || self.writes_non_pt
    }

    pub(in crate::flow) fn stateful_delve(self) -> bool {
        self.reads().graveyard.any
    }

    /// The profile covers every layered mana ability before output and cost finalization.
    pub(super) fn mana_ability_reads_board(&self, raw: &ActivatedAbilityDefinition) -> bool {
        let reads = self.stateful_abilities && ability_reads_board(raw);
        debug_assert_eq!(reads, ability_reads_board(raw));
        reads
    }

    pub(super) fn activation_mutates(self, facts: ActivationFacts, help: Help) -> bool {
        let reads = self.reads();
        facts.exhaust_closes_reuse
            || facts.funded_tap_cost
            || facts.counters
            || facts.unverified_suffix
            || facts.life
                && (reads.life
                    || reads.history.reads(HistoryReads::LIFE_CHANGE)
                    || self.stateful_triggers
                    || self.damage_replacements
                    || self.life_replacements)
            || facts.sacrifices
                && (facts.rule_source
                    || self.untracked_abilities
                    || facts.read_source
                    || reads.graveyard.any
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
    /// Another mana ability's output may read the departing source.
    pub(super) read_source: bool,
    pub(super) unverified_suffix: bool,
    pub(super) reads: bool,
}

impl ActivationFacts {
    /// `activation_mutates` holds for the union exactly when it holds for
    /// either side. It asks about a departing source only when it departs.
    pub(super) fn union(self, other: Self) -> Self {
        Self {
            funded_tap_cost: self.funded_tap_cost || other.funded_tap_cost,
            exhaust_closes_reuse: self.exhaust_closes_reuse || other.exhaust_closes_reuse,
            counters: self.counters || other.counters,
            life: self.life || other.life,
            sacrifices: self.sacrifices || other.sacrifices,
            rule_source: self.sacrifices && self.rule_source
                || other.sacrifices && other.rule_source,
            read_source: self.sacrifices && self.read_source
                || other.sacrifices && other.read_source,
            unverified_suffix: self.unverified_suffix || other.unverified_suffix,
            reads: self.reads || other.reads,
        }
    }
}

/// Read the original definition before dynamic output is priced on this board.
pub(super) fn ability_reads_board(ability: &ActivatedAbilityDefinition) -> bool {
    ability.has_dynamic_mana_output()
        || ability.restrictions.condition.is_some()
        || ability.tap_cost().is_some()
        || ability.sacrifice().is_some()
        || !ability.cost_modifications.is_empty()
}

/// The permanents whose types or colors set a mana ability's output.
struct OutputRead<'a> {
    predicate: &'a CardPredicate,
    /// Only their colors matter, so a colorless one doesn't.
    colors: bool,
}

/// What sets the output of `ability`, when it reads nothing else: "any type that
/// a land you control could produce", "any color among permanents you control".
fn output_read(ability: &ActivatedAbilityDefinition) -> Option<OutputRead<'_>> {
    let (output, []) = ability.mana_parts()? else {
        return None;
    };
    let (predicate, colors) = match output {
        Effect::AddManaPerColor { predicate }
        | Effect::AddManaOfType {
            of: ManaTypeSource::ColorsAmong(predicate),
        } => (predicate, true),
        Effect::AddManaOfType {
            of: ManaTypeSource::CouldProduce(predicate),
        } => (predicate, false),
        _ => return None,
    };
    let output_alone = ability.restrictions.condition.is_none()
        && ability.tap_cost().is_none()
        && ability.sacrifice().is_none()
        && ability.cost_modifications.is_empty();
    (output_alone && reads_only_types(predicate)).then_some(OutputRead { predicate, colors })
}

/// No tap or sacrifice during payment changes which permanents these match.
fn reads_only_types(predicate: &CardPredicate) -> bool {
    CardPredicate {
        supertype: None,
        ..predicate.clone()
    }
    .only_types_subtypes_and_colors()
}

impl Game {
    /// Whether the output of a mana ability `player` could activate reads
    /// `permanent`, so its departure can change that output.
    pub(super) fn mana_output_reads(
        &self,
        board: &LayerBoard,
        player: PlayerId,
        permanent: PermanentId,
    ) -> bool {
        board.arithmetic.stateful_abilities
            && self.iter_battlefield_permanents(player).any(|reader| {
                board
                    .view(reader)
                    .activated_abilities
                    .iter()
                    .filter_map(|ability| output_read(ability))
                    .any(|read| {
                        !(read.colors && board.view(permanent).colors.is_empty())
                            && self.permanent_matches_predicate_on_board(
                                permanent,
                                read.predicate,
                                Asker::if_present(self.permanent_object(reader)),
                                board,
                            )
                    })
            })
    }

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

/// A life-cost mana ability is only worth probing when a static reads life.
#[cfg(test)]
#[test]
fn life_cost_activation_ignores_speed_only_reads() {
    let facts = ActivationFacts {
        life: true,
        ..Default::default()
    };
    let with = |reads| {
        let mut profile = BoardArithmeticProfile::default();
        profile.finish(reads, StateReads::default());
        profile.activation_mutates(facts, Help::default())
    };
    let mut speed = StateReads::default();
    speed.speed = true;
    let mut life = StateReads::default();
    life.life = true;
    assert!(!with(speed));
    assert!(with(life));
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
                    crate::flow::layers::mana_ability_reads(ability),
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

/// Reflecting Pool runs every mana output it finds, but its own read set
/// leaves their state reads to the abilities that own them. Those count only
/// when the payment engine runs the ability. A loyalty ability's are missed:
/// nothing in the catalog makes a planeswalker a land.
#[cfg(test)]
#[test]
fn every_board_read_mana_output_reports_its_own_payment_reads() {
    use crate::state::card::{is_mana_output, mana_output_choices};

    for row in crate::cards::content_pack::default_content_pack().definitions() {
        for ability in &row.printed.activated_abilities {
            let reads_board = ability
                .effects
                .iter()
                .any(|effect| is_mana_output(effect) && mana_output_choices(effect).is_none());
            assert!(
                !reads_board
                    || ability.loyalty_cost().is_some()
                    || mana_ability_read_set(ability).is_some(),
                "{} has a mana output no payment read set covers",
                row.printed.name
            );
        }
    }
}
