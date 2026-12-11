//! Historical learning names and their optional live successors. A successor
//! without a learned row inherits the first learned predecessor in table
//! order. Stored programs keep their original vectors.

use std::collections::BTreeSet;

use super::tokens::TokenKind::{self, Field, Structure, Text, Variant};
use crate::agent::record_vocabulary::content_names;

pub const TOKENS: &[(TokenKind, &str, Option<&str>)] = &[
    // One additional-step effect names which step (CR 500.9).
    (
        Variant,
        "Effect::AdditionalEndStep",
        Some("Effect::AdditionalStep"),
    ),
    // A coin flip names how many coins it flips.
    (Variant, "Effect::FlipCoin", Some("Effect::FlipCoins")),
    // A nonland card name is `CardName` narrowed by its filter.
    (
        Variant,
        "EntryChoiceKind::NonlandCardName",
        Some("EntryChoiceKind::CardName"),
    ),
    // A cast window's price became its `cost` (`PlayCost`).
    (Field, "free", Some("cost")),
    // `Targets` is a unit variant and spells declare targets in their effects.
    (Structure, "/ObjectSelector::Targets", None),
    (Field, "targeting", None),
    // A target-priced change counts any object property.
    (Field, "per_counter", Some("per")),
    (Variant, "Toward::WebSlinging", Some("Toward::Alternative")),
    (
        Structure,
        "/Toward::WebSlinging",
        Some("/Toward::Alternative"),
    ),
    // Prefer the common "you" row when a writer predates Players.
    (
        Variant,
        "ObjectSelector::You",
        Some("ObjectSelector::Players"),
    ),
    (
        Variant,
        "ObjectSelector::TriggeringPlayer",
        Some("ObjectSelector::Players"),
    ),
    // Prefer the common target-player row when a writer predates ZoneOf.
    (
        Variant,
        "ObjectSelector::TargetPlayersZone",
        Some("ObjectSelector::ZoneOf"),
    ),
    (
        Structure,
        "/ObjectSelector::TargetPlayersZone",
        Some("/ObjectSelector::ZoneOf"),
    ),
    (
        Variant,
        "ObjectSelector::ClausePlayersZone",
        Some("ObjectSelector::ZoneOf"),
    ),
    (
        Structure,
        "/ObjectSelector::ClausePlayersZone",
        Some("/ObjectSelector::ZoneOf"),
    ),
    (
        Variant,
        "Effect::DealDamageToPlayer",
        Some("Effect::DealDamage"),
    ),
    (
        Structure,
        "/Effect::DealDamageToPlayer",
        Some("/Effect::DealDamage"),
    ),
    (
        Variant,
        "Effect::GivePlayerCounters",
        Some("Effect::PutCounters"),
    ),
    (
        Structure,
        "/Effect::GivePlayerCounters",
        Some("/Effect::PutCounters"),
    ),
    // Static restrictions already learned their own tokens. Their resolved
    // effect records keep their existing Modification::* keys.
    (
        Variant,
        "LinkedChooser::TargetPlayer",
        Some("LinkedChooser::Owner"),
    ),
    (Variant, "Modification::CantBeBlocked", None),
    (Variant, "Modification::CantBlock", None),
    (Variant, "Modification::DoesntUntap", None),
    (Variant, "Modification::CantBecomeUntapped", None),
    (Variant, "Modification::CantActivateAbilities", None),
    (Variant, "Modification::MustBeBlocked", None),
    (
        Variant,
        "Modification::MustBeBlockedByAllAble",
        Some("Restriction::MustBeBlockedByAllAble"),
    ),
    // Their canonical replacement programs already have their own vectors.
    (Variant, "Modification::ExileIfWouldDie", None),
    (Variant, "Modification::PreventCombatDamage", None),
    (Variant, "Modification::PreventDamageDealtBy", None),
    (Variant, "Modification::PreventDamageTo", None),
    (Structure, "/Modification::PreventDamageTo", None),
    (Variant, "Modification::DoubleDamageReceived", None),
    (Variant, "Modification::MultiplyTokens", None),
    (Structure, "/Modification::MultiplyTokens", None),
    (Variant, "Modification::EntersWithCounters", None),
    (Structure, "/Modification::EntersWithCounters", None),
    (Variant, "LeaveStack::AdventureExile", None),
    (Structure, "/LeaveStack::AdventureExile", None),
    (Variant, "ReplacementEffect::PreventCombatDamage", None),
    (Structure, "/ReplacementEffect::PreventCombatDamage", None),
    // PlayerHas keeps the former controller rule, and also carries other seats.
    (
        Variant,
        "StaticAbility::ControllerHas",
        Some("StaticAbility::PlayerHas"),
    ),
    (
        Structure,
        "/StaticAbility::ControllerHas",
        Some("/StaticAbility::PlayerHas"),
    ),
    (Variant, "StaticAbility::CantBeBlockedIf", None),
    (Structure, "/StaticAbility::CantBeBlockedIf", None),
    (
        Variant,
        "StaticAbility::CantAttackOrBlockUnlessYouControlAnother",
        None,
    ),
    (
        Structure,
        "/StaticAbility::CantAttackOrBlockUnlessYouControlAnother",
        None,
    ),
    (
        Variant,
        "StaticAbility::PlayersCantGainLife",
        Some("Modification::CantGainLife"),
    ),
    (
        Variant,
        "StaticAbility::CantLoseAndOpponentsCantWin",
        Some("Modification::CantLoseAndOpponentsCantWin"),
    ),
    (
        Variant,
        "StaticAbility::OpponentsCastOnlyFromHand",
        Some("Modification::CastOnlyFromHand"),
    ),
    (
        Variant,
        "Effect::OpponentsCastOnlyFromHand",
        Some("Modification::CastOnlyFromHand"),
    ),
    (Variant, "StaticAbility::Prohibit", None),
    (Structure, "/StaticAbility::Prohibit", None),
    (
        Variant,
        "ProhibitedAction::CastSource",
        Some("StaticAbility::CastOnlyIf"),
    ),
    (
        Variant,
        "ProhibitedAction::CastOrActivateNonmana",
        Some("Modification::CantCastOrActivateNonmana"),
    ),
    (
        Variant,
        "StaticAbility::FirstCoinFlipWins",
        Some("Modification::FirstCoinFlipWins"),
    ),
    (
        Variant,
        "StaticAbility::ReuseExhaustOnceEachTurn",
        Some("Modification::ReuseExhaustOnceEachTurn"),
    ),
    (
        Variant,
        "StaticAbility::ExtraPowerUpActivation",
        Some("Modification::ExtraPowerUpActivation"),
    ),
    (
        Variant,
        "StaticAbility::OpponentsRevealHands",
        Some("Modification::SeesOpponentsHands"),
    ),
    (
        Variant,
        "StaticAbility::PayLifeForMana",
        Some("Modification::PayLifeForMana"),
    ),
    (Structure, "/StaticAbility::PayLifeForMana", None),
    (
        Variant,
        "StaticAbility::SpendAnyManaToCast",
        Some("Modification::SpendAnyManaToCast"),
    ),
    (Structure, "/StaticAbility::SpendAnyManaToCast", None),
    (Variant, "StaticAbility::AdditionalLandPlayEachPlayer", None),
    (Variant, "StaticAbility::CantCast", None),
    (Structure, "/StaticAbility::CantCast", None),
    (Variant, "StaticAbility::EntersUntapped", None),
    (Structure, "/StaticAbility::EntersUntapped", None),
    (Variant, "StaticAbility::StateBasedActionDoesntApply", None),
    (
        Structure,
        "/StaticAbility::StateBasedActionDoesntApply",
        None,
    ),
    (Field, "action", None),
    (Variant, "Modification::CantBeCountered", None),
    // Printed play permissions now carry the keyword in their rules program.
    (
        Variant,
        "StaticAbility::Flashback",
        Some("PlayKeyword::Flashback"),
    ),
    (Structure, "/StaticAbility::Flashback", None),
    (Field, "extra", None),
    (
        Variant,
        "StaticAbility::Disturb",
        Some("PlayKeyword::Disturb"),
    ),
    (Structure, "/StaticAbility::Disturb", None),
    (
        Variant,
        "StaticAbility::Mayhem",
        Some("PlayKeyword::Mayhem"),
    ),
    (Structure, "/StaticAbility::Mayhem", None),
    (Variant, "CastFrom::Exiled", Some("CastFrom::Objects")),
    (Structure, "/CastFrom::Exiled", Some("/CastFrom::Objects")),
    (
        Variant,
        "Effect::TransformSource",
        Some("Effect::Transform"),
    ),
    // Event windows are one wrapper; the first learned row supplies it.
    (
        Variant,
        "TriggerCondition::ActiveIf",
        Some("TriggerCondition::While"),
    ),
    (
        Structure,
        "/TriggerCondition::ActiveIf",
        Some("/TriggerCondition::While"),
    ),
    (
        Variant,
        "TriggerCondition::WhileSourceAttacking",
        Some("TriggerCondition::While"),
    ),
    (
        Structure,
        "/TriggerCondition::WhileSourceAttacking",
        Some("/TriggerCondition::While"),
    ),
    // Announced modes live on the program of spells and triggers alike;
    // `Effect::Modal`'s learned row passes to resolution-time choices.
    (Variant, "Effect::TriggerModes", Some("Program::Modes")),
    (Structure, "/Effect::TriggerModes", Some("/Program::Modes")),
    (Variant, "TriggerProgram::Modes", Some("Program::Modes")),
    (Structure, "/TriggerProgram::Modes", Some("/Program::Modes")),
    (Variant, "Effect::Modal", Some("Effect::ChooseOne")),
    (Structure, "/Effect::Modal", Some("/Effect::ChooseOne")),
    (Variant, "PlayerSelector::Owner", Some("EntersUnder::Owner")),
    // Cost changes share one subject, optional target and amount.
    (Variant, "StaticAbility::SpellsCostLess", None),
    (Structure, "/StaticAbility::SpellsCostLess", None),
    (Variant, "StaticAbility::SpellsCostMore", None),
    (Structure, "/StaticAbility::SpellsCostMore", None),
    (Variant, "StaticAbility::CostsLess", None),
    (Structure, "/StaticAbility::CostsLess", None),
    (Variant, "StaticAbility::CostsLessIfTargets", None),
    (Structure, "/StaticAbility::CostsLessIfTargets", None),
    (Variant, "StaticAbility::ActivatedAbilitiesCostLess", None),
    (
        Structure,
        "/StaticAbility::ActivatedAbilitiesCostLess",
        None,
    ),
    (
        Variant,
        "StaticAbility::LoyaltyAbilitiesCostAdditional",
        None,
    ),
    (
        Structure,
        "/StaticAbility::LoyaltyAbilitiesCostAdditional",
        None,
    ),
    (Variant, "StaticAbility::EquipTargetingThisCostsLess", None),
    (
        Structure,
        "/StaticAbility::EquipTargetingThisCostsLess",
        None,
    ),
    (Variant, "StaticAbility::FirstEquipZeroCost", None),
    (Structure, "/StaticAbility::FirstEquipZeroCost", None),
    (Variant, "StaticAbility::SpellsCostLessMana", None),
    (Structure, "/StaticAbility::SpellsCostLessMana", None),
    (
        Variant,
        "StaticAbility::SpellsFromOutsideHandCostLess",
        None,
    ),
    (
        Structure,
        "/StaticAbility::SpellsFromOutsideHandCostLess",
        None,
    ),
    (Structure, "SpellCostReduction", None),
    (Structure, "/SpellCostReduction", None),
    (Structure, "TargetCostReduction", None),
    (Structure, "/TargetCostReduction", None),
    (Field, "cost_reduction_per", None),
    (Field, "reduce_by_source_power", None),
    (Field, "target_cost_reduction", None),
    // Scene projects remembered cards as zone objects with count and rank.
    (Variant, "Scene::PlayerFact::KnownHand", None),
    (Variant, "Scene::PlayerFact::KnownLibrary", None),
    // Cleanup is already represented by the Scene Turn step.
    (Variant, "Rule::CleanupDiscard", None),
    // Permanent scopes encode owner and controller independently with Whose.
    (Variant, "Scope::Battlefield", None),
    (Variant, "Scope::YouControl", None),
    (Variant, "Scope::OpponentsControl", None),
    (Variant, "Scope::YouOwnOpponentsControl", None),
    (Variant, "Scope::YouControlOpponentsOwn", None),
    // Each reads zones and Whose from its clause. Only dynamic bindings
    // have a one-to-one successor.
    (Variant, "Scope::Permanents", None),
    (Structure, "/Scope::Permanents", None),
    (
        Variant,
        "Scope::TargetPlayerControls",
        Some("BoundController::TargetPlayer"),
    ),
    (
        Variant,
        "Scope::ChosenPlayerControls",
        Some("BoundController::ChosenPlayer"),
    ),
    (
        Variant,
        "Scope::DamagedBySourceInCombat",
        Some("BoundController::DamagedBySourceInCombat"),
    ),
    (Variant, "ObjectSelector::ZoneMatching", None),
    (Structure, "/ObjectSelector::ZoneMatching", None),
    // This already has a learned row. Trigger occurrences supply its binding.
    (Variant, "ObjectSelector::ExactSource", None),
    // Static and entry scopes now express controller and owner with Whose.
    (Variant, "StaticScope::All", None),
    (Structure, "/StaticScope::All", None),
    (Variant, "StaticScope::Other", None),
    (Structure, "/StaticScope::Other", None),
    (Variant, "StaticScope::YouControl", None),
    (Structure, "/StaticScope::YouControl", None),
    (Variant, "StaticScope::OtherYouControl", None),
    (Structure, "/StaticScope::OtherYouControl", None),
    (Variant, "StaticScope::OpponentsControl", None),
    (Structure, "/StaticScope::OpponentsControl", None),
    (Variant, "EntryScope::OtherYouControl", None),
    (Structure, "/EntryScope::OtherYouControl", None),
    (Variant, "EntryCopyScope::OtherYouControl", None),
    (Structure, "/EntryCopyScope::OtherYouControl", None),
    // Damage scopes use named variants and separate player and permanent filters.
    (Structure, "DamageSource", None),
    (Structure, "/DamageSource", None),
    (Structure, "DamageRecipient", None),
    (Structure, "/DamageRecipient", None),
    (Field, "this", None),
    (Field, "attached", None),
    (Field, "except_source", None),
    // Each old spending variant supplied only part of a live predicate.
    (Variant, "SpendPredicate::CastSubtype", None),
    (Structure, "/SpendPredicate::CastSubtype", None),
    (Variant, "SpendPredicate::ActivateSubtype", None),
    (Structure, "/SpendPredicate::ActivateSubtype", None),
    (Variant, "SpendPredicate::CastCreatureSubtype", None),
    (Structure, "/SpendPredicate::CastCreatureSubtype", None),
    (Variant, "SpendPredicate::CastSpell", None),
    (Structure, "/SpendPredicate::CastSpell", None),
    (Variant, "SpendPredicate::ActivateCreatureSubtype", None),
    (Structure, "/SpendPredicate::ActivateCreatureSubtype", None),
    (Variant, "SpendPredicate::ActivateCardType", None),
    (Structure, "/SpendPredicate::ActivateCardType", None),
    (Variant, "SpendPredicate::ActivateEquip", None),
    // Ability kind now sits inside the stack ability domain.
    (Field, "ability_kind", None),
    // Target clauses now serialize their domains and restrictions separately.
    (Variant, "TargetSpec::Ability", None),
    (Structure, "/TargetSpec::Ability", None),
    (Variant, "TargetSpec::AnyTarget", None),
    (Structure, "/TargetSpec::AnyTarget", None),
    (Variant, "TargetSpec::Creature", None),
    (Structure, "/TargetSpec::Creature", None),
    (Variant, "TargetSpec::CreatureOpponentControls", None),
    (Structure, "/TargetSpec::CreatureOpponentControls", None),
    (Variant, "TargetSpec::CreatureOrSpell", None),
    (Structure, "/TargetSpec::CreatureOrSpell", None),
    (Variant, "TargetSpec::CreatureYouControl", None),
    (Structure, "/TargetSpec::CreatureYouControl", None),
    (Variant, "TargetSpec::GraveyardCard", None),
    (Structure, "/TargetSpec::GraveyardCard", None),
    (Variant, "TargetSpec::GraveyardCardOpponentOwns", None),
    (Structure, "/TargetSpec::GraveyardCardOpponentOwns", None),
    (Variant, "TargetSpec::GraveyardCardYouOwn", None),
    (Structure, "/TargetSpec::GraveyardCardYouOwn", None),
    (
        Variant,
        "TargetSpec::GraveyardCardYouOwnWithinSourcePower",
        None,
    ),
    (
        Structure,
        "/TargetSpec::GraveyardCardYouOwnWithinSourcePower",
        None,
    ),
    (Variant, "TargetSpec::LandYouControl", None),
    (Structure, "/TargetSpec::LandYouControl", None),
    (Variant, "TargetSpec::Opponent", None),
    (Structure, "/TargetSpec::Opponent", None),
    (Variant, "TargetSpec::OpponentOrPlaneswalker", None),
    (Structure, "/TargetSpec::OpponentOrPlaneswalker", None),
    (Variant, "TargetSpec::Permanent", None),
    (Structure, "/TargetSpec::Permanent", None),
    (Variant, "TargetSpec::PermanentOpponentControls", None),
    (Structure, "/TargetSpec::PermanentOpponentControls", None),
    (Variant, "TargetSpec::PermanentOrGraveyardCard", None),
    (Structure, "/TargetSpec::PermanentOrGraveyardCard", None),
    (Variant, "TargetSpec::PermanentYouControl", None),
    (Structure, "/TargetSpec::PermanentYouControl", None),
    (Variant, "TargetSpec::PermanentYouOwn", None),
    (Structure, "/TargetSpec::PermanentYouOwn", None),
    (Variant, "TargetSpec::Player", None),
    (Structure, "/TargetSpec::Player", None),
    (Variant, "TargetSpec::PlayerOrPlaneswalker", None),
    (Structure, "/TargetSpec::PlayerOrPlaneswalker", None),
    (Variant, "TargetSpec::Spell", None),
    (Structure, "/TargetSpec::Spell", None),
    (Variant, "TargetSpec::SpellMatching", None),
    (Structure, "/TargetSpec::SpellMatching", None),
    (Variant, "TargetSpec::SpellOrAbility", None),
    (Structure, "/TargetSpec::SpellOrAbility", None),
    (Variant, "TargetSpec::SpellOrAbilityWithSingleTarget", None),
    (
        Structure,
        "/TargetSpec::SpellOrAbilityWithSingleTarget",
        None,
    ),
    (Variant, "TargetSpec::SpellOrPermanent", None),
    (Structure, "/TargetSpec::SpellOrPermanent", None),
    // One countering verb reaches spells and abilities alike. It inherits
    // the counterspells' learned vector; a stored row has one successor, so
    // the never-authored ability verb retires without one.
    (Variant, "Effect::CounterAbility", None),
    (Structure, "/Effect::CounterAbility", None),
    (Variant, "Effect::CounterSpell", Some("Effect::Counter")),
    (Structure, "/Effect::CounterSpell", Some("/Effect::Counter")),
    // Attaching the source is the default attachment of one attach verb.
    (Variant, "Effect::AttachSourceTo", Some("Effect::Attach")),
    (
        Structure,
        "/Effect::AttachSourceTo",
        Some("/Effect::Attach"),
    ),
    // Inherited activated abilities name the zone their donors are in.
    (
        Variant,
        "StaticAbility::HasActivatedAbilitiesOfExiled",
        Some("StaticAbility::HasActivatedAbilitiesOf"),
    ),
    (
        Structure,
        "/StaticAbility::HasActivatedAbilitiesOfExiled",
        Some("/StaticAbility::HasActivatedAbilitiesOf"),
    ),
    // A permanent's own additional land play is a player rule it gives its
    // controller, and "first on your own turn" is the reduction's condition.
    (Variant, "StaticAbility::AdditionalLandPlay", None),
    (Field, "first_on_own_turn", None),
    // An entry's added type is one of its CR 611.2e entry modifications.
    (Field, "add_type", Some("entry_modifications")),
    // A countered spell's exile names which spells it exiles (CR 614.1a).
    (Field, "exile", Some("exile_if")),
    // How a clause's targets stand to each other is one `together` relation.
    (Field, "shares_creature_type", Some("together")),
    (Field, "distinct_card_types", None),
    (Field, "same_graveyard", None),
    // Every library placement is an `Effect::Move` to a `LibraryEnd`;
    // "second from the top" is `LibraryEnd::FromTop(2)`.
    (Variant, "Effect::PlaceTargetInLibrary", None),
    (Structure, "/Effect::PlaceTargetInLibrary", None),
    (Variant, "EventBinding::PlaceInLibrary", None),
    (Structure, "/EventBinding::PlaceInLibrary", None),
    (Field, "second_from_top", None),
    // "Look at the top N cards" is a `SelectCards` from `LibraryTop`
    // whose rest is an `Effect::Move` to a `LibraryEnd`.
    (Variant, "Effect::LookAndSelect", None),
    (Structure, "/Effect::LookAndSelect", None),
    (Field, "random_order", None),
    (Field, "to_battlefield", None),
    (Field, "min_select", None),
    (Field, "max_select", None),
    // A discard of several cards is one simultaneous batch bound `ThisWay`;
    // the binding no longer counts the cards still to discard.
    (Variant, "EventBinding::Discard", None),
    (Structure, "/EventBinding::Discard", None),
    // Graveyard departures are one event with an owner, card predicate and
    // per-card or per-batch count; Fang's "one or more cards" is its batch form.
    (
        Variant,
        "TriggerCondition::CardsLeaveYourGraveyard",
        Some("TriggerCondition::LeavesGraveyard"),
    ),
    // A Saga's lore counter is the `Lore` kind of the generic counter-put check.
    (
        Variant,
        "Condition::PutLoreCounterOnSourceThisTurn",
        Some("Condition::PutCounterOnSourceThisTurn"),
    ),
    // "Discard a card at random" is a random `SelectCards` from the hand.
    (Variant, "Effect::DiscardAtRandom", None),
    // Multi-source creature power damage uses `Effect::DealDamage` with `by`
    // and per-source `ObjectSelector::Affected`.
    (
        Variant,
        "Effect::TargetCreaturesDealPowerDamageToLastTarget",
        None,
    ),
    // Counter removal costs use the existing RemoveCounters token.
    (Variant, "CostComponent::Remove", None),
    (Structure, "/CostComponent::Remove", None),
    // "Each player chooses" is one `EachPlayerChooses` walk over
    // `SelectCards`; the verb that follows reads `Selected`/`Unselected`.
    (Variant, "Effect::EachPlayerChoosesToExile", None),
    (Structure, "/Effect::EachPlayerChoosesToExile", None),
    (Variant, "Effect::EachPlayerKeepsCreatures", None),
    (Structure, "/Effect::EachPlayerKeepsCreatures", None),
    (Variant, "Effect::EachPlayerSacrifices", None),
    (Structure, "/Effect::EachPlayerSacrifices", None),
    (Text, "chosen to exile", None),
    (Text, "exile choice", None),
    (Text, "kept permanent", None),
    (Text, "permanents each player sacrifices", None),
    // A distinct-name search is `SelectCards { distinct_names }`; an
    // opponent's split of revealed cards is `OpponentChoosesRevealed`.
    (Variant, "Effect::SearchDistinctNames", None),
    (Structure, "/Effect::SearchDistinctNames", None),
    (Variant, "DistinctSearchEnd::OpponentSplits", None),
    (Structure, "/DistinctSearchEnd::OpponentSplits", None),
    (Variant, "DistinctSearchEnd::Hand", None),
    (Field, "end", None),
    (Text, "distinct name search", None),
    (Text, "selected distinct names", None),
    (Text, "revealed lands", None),
    (Text, "graveyard choices remaining", None),
    (
        Text,
        "hand choices remaining",
        Some("revealed choices remaining"),
    ),
    // Resolution casts are one `MayCast` window; a cascade's bound is an
    // ordinary spell mana value limit.
    (Variant, "Effect::CopyAndCast", None),
    (Structure, "/Effect::CopyAndCast", None),
    (Variant, "Effect::Cascade", None),
    (Variant, "Effect::CastFromHandFree", None),
    (Structure, "/Effect::CastFromHandFree", None),
    (Variant, "Effect::ExileUntilNonlandCastFree", None),
    (Structure, "/Effect::ExileUntilNonlandCastFree", None),
    (Variant, "Effect::ExileEachLibraryTopCastFree", None),
    (Variant, "Effect::CastLibraryTopFree", None),
    (Variant, "Effect::MayCastExiled", None),
    (Structure, "/Effect::MayCastExiled", None),
    (Variant, "Effect::CastFromGraveyard", None),
    (Structure, "/Effect::CastFromGraveyard", None),
    (Variant, "Effect::CastExiledWithSource", None),
    (Structure, "/Effect::CastExiledWithSource", None),
    (Field, "max_total_mana_value", None),
    (
        Field,
        "total_mana_value_x",
        Some("total_mana_value_at_most"),
    ),
    (Field, "below", None),
    (Field, "exile_instants_and_sorceries", None),
    (Variant, "Condition::AttachedCountersAtLeast", None),
    (Structure, "/Condition::AttachedCountersAtLeast", None),
    (Variant, "Condition::AtMostHalfStartingLife", None),
    (Variant, "Condition::BattlefieldAtLeast", None),
    (Structure, "/Condition::BattlefieldAtLeast", None),
    (Variant, "Condition::CardsDrawnAtLeast", None),
    (Structure, "/Condition::CardsDrawnAtLeast", None),
    (Variant, "Condition::CardsInHandAtLeast", None),
    (Structure, "/Condition::CardsInHandAtLeast", None),
    (Variant, "Condition::ControlsAtLeast", None),
    (Structure, "/Condition::ControlsAtLeast", None),
    (Variant, "Condition::ControlsUnownedAtLeast", None),
    (Structure, "/Condition::ControlsUnownedAtLeast", None),
    (Variant, "Condition::GraveyardAtLeast", None),
    (Structure, "/Condition::GraveyardAtLeast", None),
    (Variant, "Condition::LifeAtLeast", None),
    (Structure, "/Condition::LifeAtLeast", None),
    (Variant, "Condition::PermanentsEnteredThisTurnAtLeast", None),
    (
        Structure,
        "/Condition::PermanentsEnteredThisTurnAtLeast",
        None,
    ),
    (
        Variant,
        "PlayerQuantity::CreaturesAttackedThisTurn",
        Some("EffectValue::AttackedThisTurn"),
    ),
    (
        Variant,
        "Modification::ProtectionFromEverything",
        Some("StaticAbility::Protection"),
    ),
    (
        Variant,
        "Modification::ProtectionFromOpponents",
        Some("StaticAbility::Protection"),
    ),
    (Variant, "Condition::OpponentControlsMoreCreatures", None),
    (Variant, "Condition::OpponentHasMoreCardsInHand", None),
    (Variant, "Condition::OpponentLostLifeThisTurnAtLeast", None),
    (
        Structure,
        "/Condition::OpponentLostLifeThisTurnAtLeast",
        None,
    ),
    (Variant, "Condition::SacrificedThisTurnAtLeast", None),
    (Structure, "/Condition::SacrificedThisTurnAtLeast", None),
    (Variant, "Condition::SourceCountersAtLeast", None),
    (Structure, "/Condition::SourceCountersAtLeast", None),
    (Variant, "Condition::TargetDealtDamageThisTurn", None),
    (Variant, "LayerCount::CardsInHand", None),
    (Variant, "LayerCount::ChosenPlayerControls", None),
    (Structure, "/LayerCount::ChosenPlayerControls", None),
    (Variant, "AdditionalCost::RevealOr", None),
    (Structure, "/AdditionalCost::RevealOr", None),
    (Variant, "LayerCount::ColorsAmong", None),
    (Structure, "/LayerCount::ColorsAmong", None),
    (Variant, "LayerCount::CountersOn", None),
    (Structure, "/LayerCount::CountersOn", None),
    (Variant, "LayerCount::CreatureTypes", None),
    (Structure, "/LayerCount::CreatureTypes", None),
    (Variant, "LayerCount::Distinct", None),
    (Structure, "/LayerCount::Distinct", None),
    (Variant, "LayerCount::Graveyard", None),
    (Structure, "/LayerCount::Graveyard", None),
    (Variant, "LayerCount::SourceCounters", None),
    (Structure, "/LayerCount::SourceCounters", None),
    (Variant, "LayerCount::YouControl", None),
    (Structure, "/LayerCount::YouControl", None),
    (Variant, "LayerValue::Count", None),
    (Structure, "/LayerValue::Count", None),
    (Variant, "LayerValue::Fixed", None),
    (Structure, "/LayerValue::Fixed", None),
    (Variant, "LayerValue::GraveyardCardTypes", None),
    (Structure, "/LayerValue::GraveyardCardTypes", None),
    (Variant, "LayerValue::ManaValue", None),
    (Variant, "LayerValue::Scaled", None),
    (Structure, "/LayerValue::Scaled", None),
    (Variant, "StaticAbility::CostsLessByGreatestPower", None),
    (Structure, "/StaticAbility::CostsLessByGreatestPower", None),
    (Variant, "StaticAbility::CostsLessPerGraveyardCard", None),
    (Structure, "/StaticAbility::CostsLessPerGraveyardCard", None),
    (Variant, "StaticAbility::CostsLessPerPermanent", None),
    (Structure, "/StaticAbility::CostsLessPerPermanent", None),
    (
        Variant,
        "StaticAbility::CostsLessPerPermanentOnBattlefield",
        None,
    ),
    (
        Text,
        "cascade mana value limit",
        Some("spell mana value limit"),
    ),
    (
        Structure,
        "/StaticAbility::CostsLessPerPermanentOnBattlefield",
        None,
    ),
    (Field, "factor", None),
    (Field, "divisor", None),
    (Field, "offset", None),
    (Variant, "StaticAbility::UseToughnessIfGreater", None),
    (Structure, "/StaticAbility::UseToughnessIfGreater", None),
    (Variant, "ToughnessUse::CombatDamage", None),
    (Variant, "ToughnessUse::Station", None),
    (
        Variant,
        "ReplacementEffect::EntersTappedUnlessControls",
        None,
    ),
    (
        Structure,
        "/ReplacementEffect::EntersTappedUnlessControls",
        None,
    ),
    (Variant, "EffectValue::DistinctManaValues", None),
    (Variant, "StaticAbility::AttacksDespiteDefender", None),
    (Structure, "/StaticAbility::AttacksDespiteDefender", None),
    (Structure, "/EffectValue::DistinctManaValues", None),
    (
        Variant,
        "EffectValue::TriggerDamage",
        Some("EffectValue::TriggeringAmount"),
    ),
    (Variant, "EffectValue::AttachedCreaturePower", None),
    (Variant, "EffectValue::AttackingMatching", None),
    (Structure, "/EffectValue::AttackingMatching", None),
    (Variant, "EffectValue::BattlefieldMatching", None),
    (Structure, "/EffectValue::BattlefieldMatching", None),
    (Variant, "EffectValue::CardsDrawnMinus", None),
    (Structure, "/EffectValue::CardsDrawnMinus", None),
    // The last live hand-size token seeds the player quantity. Older layer
    // programs retain their distinct LayerCount vector.
    (
        Variant,
        "EffectValue::CardsInHand",
        Some("PlayerQuantity::CardsInHand"),
    ),
    (Variant, "EffectValue::DistinctKeywords", None),
    (Structure, "/EffectValue::DistinctKeywords", None),
    (Field, "listed", None),
    (Variant, "EffectValue::CreaturesAttackedThisTurn", None),
    (Variant, "EffectValue::CreaturesDiedThisTurn", None),
    (Variant, "Condition::CreatureDiedThisTurn", None),
    (Variant, "EffectValue::Sum", None),
    (Structure, "/EffectValue::Sum", None),
    (Variant, "EffectValue::Min", None),
    (Structure, "/EffectValue::Min", None),
    (Variant, "EffectValue::CreaturesWithCounters", None),
    (Variant, "EffectValue::DeathCountersMinus", None),
    (Structure, "/EffectValue::DeathCountersMinus", None),
    (Variant, "EffectValue::GraveyardMatching", None),
    (Structure, "/EffectValue::GraveyardMatching", None),
    (Variant, "EffectValue::GreatestPowerYouControl", None),
    (Structure, "/EffectValue::GreatestPowerYouControl", None),
    (Variant, "EffectValue::GreatestSharedCreatureType", None),
    (Variant, "EffectValue::LifeAboveStarting", None),
    (Structure, "/EffectValue::LifeAboveStarting", None),
    (Variant, "EffectValue::LifeGainedThisTurn", None),
    (Structure, "/EffectValue::LifeGainedThisTurn", None),
    (Variant, "EffectValue::LifeLostThisTurn", None),
    (Structure, "/EffectValue::LifeLostThisTurn", None),
    (Variant, "EffectValue::LifeTotal", None),
    (Structure, "/EffectValue::LifeTotal", None),
    (Variant, "EffectValue::LoyaltyActivationsThisTurn", None),
    (Structure, "/EffectValue::LoyaltyActivationsThisTurn", None),
    (Variant, "EffectValue::NegativeX", None),
    (
        Variant,
        "EffectValue::OwnedPermanentsOpponentsControl",
        None,
    ),
    (Variant, "EffectValue::PermanentsSacrificedThisTurn", None),
    (Variant, "EffectValue::Scaled", None),
    (Structure, "/EffectValue::Scaled", None),
    (Variant, "EffectValue::SourcePower", None),
    (Variant, "EffectValue::SpellManaSpent", None),
    (Structure, "/EffectValue::SpellManaSpent", None),
    (Variant, "EffectValue::SpellManaValue", None),
    (Structure, "/EffectValue::SpellManaValue", None),
    (Variant, "EffectValue::TargetPower", None),
    (
        Variant,
        "EffectValue::TargetShare",
        Some("EffectValue::TargetDivision"),
    ),
    (Text, "target shares", Some("target divisions")),
    (Variant, "EffectValue::TargetToughness", None),
    (Variant, "EffectValue::TriggeringManaValue", None),
    (Variant, "EffectValue::TriggeringPower", None),
    (Field, "base", None),
    (Field, "subtract", None),
    (Field, "value", None),
    (Variant, "EffectValue::Half", None),
    (Structure, "/EffectValue::Half", None),
    (Variant, "ReplacementEffect::EntersAsCopyOfThis", None),
    (Structure, "/ReplacementEffect::EntersAsCopyOfThis", None),
    (Variant, "SpellTargetFilter::TargetsThis", None),
    (
        Variant,
        "SpellTargetFilter::TargetsMatching",
        Some("SpellTargetFilter::Matches"),
    ),
    (
        Structure,
        "/SpellTargetFilter::TargetsMatching",
        Some("/SpellTargetFilter::Matches"),
    ),
    (
        Variant,
        "SpellTargetFilter::Only",
        Some("SpellTargetQuantifier::Only"),
    ),
    (Structure, "/SpellTargetFilter::Only", None),
    (
        Variant,
        "EffectValue::PowerTappedToPay",
        Some("EffectValue::StationAmount"),
    ),
    (
        Variant,
        "EffectValue::SpellsCastThisTurn",
        Some("EffectValue::TurnHistory"),
    ),
    (Variant, "EffectValue::SpellsCastLastTurn", None),
    (Structure, "/EffectValue::SpellsCastLastTurn", None),
    (Variant, "CastBy::AllPlayers", None),
    (Variant, "CastBy::MostByOnePlayer", None),
    (
        Variant,
        "Effect::CopyTriggeringSpellForEach",
        Some("Effect::CopySpell"),
    ),
    (
        Structure,
        "/Effect::CopyTriggeringSpellForEach",
        Some("/Effect::CopySpell"),
    ),
    (
        Variant,
        "Redirect::OwnerLibraryShuffled",
        Some("ReplacementZone::OwnerLibrary"),
    ),
    (
        Structure,
        "/Redirect::OwnerLibraryShuffled",
        Some("/ReplacementZone::OwnerLibrary"),
    ),
    (
        Variant,
        "ReplacementEffect::PreventCombatDamageToOrFromSelf",
        None,
    ),
    (
        Variant,
        "ReplacementEffect::OpponentDamagePlusCounters",
        None,
    ),
    (
        Structure,
        "/ReplacementEffect::OpponentDamagePlusCounters",
        None,
    ),
    (Field, "creature_source", None),
    (Field, "source_by", None),
    (Variant, "StaticAbility::PtBuff", None),
    (Structure, "/StaticAbility::PtBuff", None),
    (Structure, "StaticPtBuff", None),
    (Structure, "/StaticPtBuff", None),
    (Field, "per_creature_type_max", None),
    (Field, "per_color_among", None),
    (Field, "per_graveyard_matching", None),
    (Variant, "StaticAbility::CharacteristicPower", None),
    (Structure, "/StaticAbility::CharacteristicPower", None),
    (Variant, "StaticAbility::CharacteristicPt", None),
    (Structure, "/StaticAbility::CharacteristicPt", None),
    (Variant, "PowerCda::CountersOnLandsYouControl", None),
    (Variant, "PowerCda::CreaturesYouControl", None),
    (Variant, "PowerCda::GraveyardMatching", None),
    (Structure, "/PowerCda::GraveyardMatching", None),
    (Variant, "PowerCda::GraveyardMatchingBy", None),
    (Structure, "/PowerCda::GraveyardMatchingBy", None),
    (Variant, "Condition::CastFromGraveyard", None),
    (Variant, "ReplacementEffect::EntersWithXCounters", None),
    (Structure, "/ReplacementEffect::EntersWithXCounters", None),
    (
        Variant,
        "ReplacementEffect::EntersWithPlusOneCounters",
        None,
    ),
    (
        Structure,
        "/ReplacementEffect::EntersWithPlusOneCounters",
        None,
    ),
    (Variant, "ReplacementEffect::ExileInsteadOfGraveyard", None),
    (
        Structure,
        "/ReplacementEffect::ExileInsteadOfGraveyard",
        None,
    ),
    (Variant, "Modification::ControlChanged", None),
    (Variant, "AttackSize::WithAnother", None),
    (
        Variant,
        "ReplacementEffect::PreventDamageToController",
        None,
    ),
    (
        Structure,
        "/ReplacementEffect::PreventDamageToController",
        None,
    ),
    (Variant, "ReplacementEffect::DoubleDamageToController", None),
    (
        Structure,
        "/ReplacementEffect::DoubleDamageToController",
        None,
    ),
    (Structure, "/Effect::SearchLandsOpponentSplits", None),
    (Structure, "/ManaUse", None),
    (Structure, "/TriggerCondition::AttacksAlone", None),
    (
        Structure,
        "/TriggerCondition::CreatureDealsCombatDamageToPlayer",
        None,
    ),
    (
        Structure,
        "/TriggerCondition::OneOrMoreDealCombatDamageToPlayer",
        None,
    ),
    (
        Structure,
        "/TriggerCondition::OpponentDrawsNthCardThisTurn",
        None,
    ),
    (Structure, "/TriggerCondition::PlayerCastsSpell", None),
    (
        Structure,
        "/TriggerCondition::YouCastNthSpellThisTurn",
        None,
    ),
    (Structure, "/TriggerCondition::YouCastSpell", None),
    (Structure, "/TriggerCondition::YouDrawNthCardThisTurn", None),
    (
        Structure,
        "/TriggerCondition::YouPutCountersOnCreature",
        None,
    ),
    (Structure, "/TriggerSubject::Another", None),
    (Structure, "/TriggerSubject::AnotherYouControl", None),
    (Structure, "/TriggerSubject::AnyYouControl", None),
    (Structure, "ManaUse", None),
    (Variant, "Effect::WinWithDistinctGates", None),
    (Variant, "Effect::SearchLandsOpponentSplits", None),
    (Variant, "Effect::FightLastTarget", Some("Effect::Fight")),
    (
        Variant,
        "Effect::RevealUntilToHand",
        Some("Effect::RevealUntil"),
    ),
    (
        Structure,
        "/Effect::RevealUntilToHand",
        Some("/Effect::RevealUntil"),
    ),
    (Variant, "StaticAbility::LegendRuleDoesntApply", None),
    (Variant, "TriggerCondition::AttacksAlone", None),
    (Variant, "TriggerCondition::AttacksWithAnother", None),
    (Variant, "TriggerCondition::BeginningOfEachUpkeep", None),
    (Variant, "TriggerCondition::BeginningOfYourCombat", None),
    (Variant, "TriggerCondition::BeginningOfYourEndStep", None),
    (
        Variant,
        "TriggerCondition::BeginningOfYourFirstMainPhase",
        None,
    ),
    (Variant, "TriggerCondition::BeginningOfYourUpkeep", None),
    (
        Variant,
        "TriggerCondition::CreatureDealsCombatDamageToPlayer",
        None,
    ),
    (
        Variant,
        "TriggerCondition::OneOrMoreDealCombatDamageToPlayer",
        None,
    ),
    (
        Variant,
        "TriggerCondition::OpponentDrawsNthCardThisTurn",
        None,
    ),
    (Variant, "TriggerCondition::OpponentSearchesLibrary", None),
    // One counter-placement trigger names its subject and optional kind.
    (Variant, "TriggerCondition::PutsCounters", None),
    (Structure, "/TriggerCondition::PutsCounters", None),
    (Variant, "TriggerCondition::PlayerCastsSpell", None),
    (Variant, "TriggerCondition::YouBend", None),
    (Variant, "TriggerCondition::YouCastNthSpellThisTurn", None),
    (Variant, "TriggerCondition::YouCastSpell", None),
    (Variant, "TriggerCondition::YouDrawNthCardThisTurn", None),
    (Variant, "TriggerCondition::YouPutCountersOnCreature", None),
    (Variant, "TriggerCondition::YouScryOrSurveil", None),
    (Variant, "TriggerSubject::Another", None),
    (Variant, "TriggerSubject::AnotherYouControl", None),
    (Variant, "TriggerSubject::AnyYouControl", None),
    // Auras and Equipment share one attachment subject.
    (
        Variant,
        "TriggerSubject::EnchantedCreature",
        Some("TriggerSubject::Attached"),
    ),
    (Field, "abilities", None),
    (Field, "controller_only", None),
    (Field, "if_cast", None),
    (Field, "recipient_by", None),
    (Field, "opponent_picks", None),
    (Field, "picks", None),
    (Field, "restricted", None),
    (Field, "spells", None),
    (Variant, "Effect::EachPlayerSacrificesCreatures", None),
    (Text, "creatures each player sacrifices", None),
    (Text, "kept creature", None),
    (Structure, "/Effect::EachPlayerSacrificesCreatures", None),
    (Text, "attached at activation", None),
    (Text, "land choices remaining", None),
    (Text, "selected lands", None),
    // Split into `contribution` facts naming how and toward what each paid.
    (Text, "waterbend contributions", None),
    // GrantPlay replaces ExileTopCardsToPlay and GrantGraveyardCastThisTurn;
    // CardPredicate.keyword replaces flying/deathtouch; ManaClass.expiry replaces combat.
    (Variant, "Effect::ExileTopCardsToPlay", None),
    (Structure, "/Effect::ExileTopCardsToPlay", None),
    (
        Variant,
        "Effect::GrantGraveyardCastThisTurn",
        Some("Effect::GrantPlay"),
    ),
    (
        Structure,
        "/Effect::GrantGraveyardCastThisTurn",
        Some("/Effect::GrantPlay"),
    ),
    (Field, "flying", None),
    (Field, "deathtouch", None),
    (Field, "combat", None),
    // Source, grantor and discard costs became `PaymentCost::Object`
    // (`ObjectSelector` × `How`) and `PaymentCost::Discard` in `costs`.
    (Field, "sacrifice_source", None),
    (Field, "exile_source", None),
    (Field, "return_source", None),
    (Field, "discard_source", None),
    (Field, "discard_card", None),
    (Field, "exile_grantor", None),
    (Field, "tap_grantor", None),
    // Chosen tap, crew/saddle/station, counter, sacrifice and life
    // activation costs became `PaymentCost` entries in `costs`.
    (Field, "tap_cost", None),
    (Field, "remove_counters", None),
    (Field, "add_counters", None),
    (Field, "life_cost", None),
    (Field, "sacrifice", None),
    (Field, "crew", None),
    (Field, "saddle", None),
    (Field, "station", None),
    // {T} became `PaymentCost::Object { what: This, how: Tapped }`; the
    // activation's loyalty symbol is `PaymentCost::Loyalty` (the printed
    // `loyalty` field stays live).
    (Field, "tap_source", None),
    // Mandatory spell costs became `AdditionalCost::Pay` with a `PaymentCost`
    // (an `AnyOf` for "or"); the mana alternative left `SacrificeCost`.
    (Variant, "AdditionalCost::Sacrifice", None),
    (Structure, "/AdditionalCost::Sacrifice", None),
    (Variant, "AdditionalCost::PayLifeOrMana", None),
    (Structure, "/AdditionalCost::PayLifeOrMana", None),
    (Field, "life", None),
    (Variant, "AdditionalCost::ForageOr", None),
    (Structure, "/AdditionalCost::ForageOr", None),
    (Variant, "AdditionalCost::RequiredWaterbend", None),
    (Structure, "/AdditionalCost::RequiredWaterbend", None),
    // Optional waterbend and teamwork are `AdditionalCost::Optional` payments.
    (Variant, "AdditionalCost::Waterbend", None),
    (Structure, "/AdditionalCost::Waterbend", None),
    (Variant, "AdditionalCost::Teamwork", None),
    (Structure, "/AdditionalCost::Teamwork", None),
    (Variant, "AdditionalCost::Discard", None),
    (Field, "or_mana", None),
    // Player damage uses the committed noncombat-damage count in turn history.
    (Variant, "Condition::WasDealtNoncombatDamageThisTurn", None),
    (
        Structure,
        "/Condition::WasDealtNoncombatDamageThisTurn",
        None,
    ),
    (
        Structure,
        "/EffectValue::PermanentsSacrificedThisTurn",
        None,
    ),
    (Structure, "/Condition::CreatureDiedThisTurn", None),
    // Composed attachment, turn-history and target checks carry these meanings.
    (Variant, "Condition::AttachedMatches", None),
    (Structure, "/Condition::AttachedMatches", None),
    (Variant, "Condition::AttachedToYours", None),
    (Structure, "/Condition::AttachedToYours", None),
    (Variant, "Condition::DealtNoncombatDamage", None),
    (Structure, "/Condition::DealtNoncombatDamage", None),
    (Variant, "Condition::LandEnteredThisTurn", None),
    (Variant, "Condition::AttackedWithThisTurn", None),
    (
        Structure,
        "/Condition::AttackedWithThisTurn",
        Some("/Condition::AttackedThisTurn"),
    ),
    (Variant, "Condition::TargetControlledByYou", None),
    (Variant, "Condition::TargetIsSource", None),
    // Source relations and composed exclusions replace these predicate fields.
    (Field, "namesake", None),
    (Field, "chosen_subtype", None),
    (Field, "chosen_name", None),
    (Field, "not_flying", None),
    (Field, "not_subtypes", None),
    (Field, "not_card_types", None),
    (Field, "nonbasic", None),
    (Field, "nonlegendary", None),
    // MTG-612: unnamed tokens with several subtypes; one-subtype names stay
    // live as subtype text.
    (Text, "Cat Beast", Some("Cat Beast Token")),
    (Text, "Dwarf Berserker", Some("Dwarf Berserker Token")),
    (Text, "Elf Warrior", Some("Elf Warrior Token")),
    (Text, "Forest Tentacle", Some("Forest Tentacle Token")),
    (Text, "Human Soldier", Some("Human Soldier Token")),
    (Text, "Phyrexian Goblin", Some("Phyrexian Goblin Token")),
    // "Enters tapped" for permanents other than the source is a replacement
    // effect over an `EntryScope` (`ReplacementEffect::EntersTapped { on }`),
    // not a static ability; graveyard replacements over cards (or cards and
    // tokens when `include_tokens` is set) are one
    // `GraveyardMover::Matching { whose, predicate, include_tokens }`.
    (Variant, "StaticAbility::EntersTapped", None),
    (Structure, "/StaticAbility::EntersTapped", None),
    (Variant, "EntersUnder::AnyPlayer", None),
    (Variant, "EntersUnder::Opponent", None),
    (
        Variant,
        "EntersUnder::EnchantedPlayer",
        Some("EntryScope::EnchantedPlayer"),
    ),
    (Variant, "GraveyardMover::OwnedBy", None),
    (Structure, "/GraveyardMover::OwnedBy", None),
    (Variant, "StaticAbility::OpponentsEnterTapped", None),
    (Structure, "/StaticAbility::OpponentsEnterTapped", None),
    // Play permissions describe scope, limits and terms independently.
    // `PlayCost::OwnManaCost` is new: no previous token named that cost alone.
    (Variant, "StaticAbility::PlayUnownedExiledWithCounter", None),
    (
        Structure,
        "/StaticAbility::PlayUnownedExiledWithCounter",
        None,
    ),
    (Variant, "StaticAbility::PlayExiledWithCounter", None),
    (Structure, "/StaticAbility::PlayExiledWithCounter", None),
    (Structure, "CounterExilePlay", None),
    (Structure, "/CounterExilePlay", None),
    (Variant, "StaticAbility::CastFromLibraryTop", None),
    (Structure, "/StaticAbility::CastFromLibraryTop", None),
    (Variant, "StaticAbility::PlayExiledWithSource", None),
    (Variant, "StaticAbility::PlayGraveyardByPermanentType", None),
    (Variant, "StaticAbility::GraveyardSpellsHaveFlashback", None),
    // Convoke, improvise and delve left `AdditionalCost` for
    // `mana_assists`; the grant split into `SpellsHaveAssist` and
    // `SpellsHaveAlternative`.
    (Variant, "AdditionalCost::Convoke", None),
    (Structure, "/AdditionalCost::Convoke", None),
    (Variant, "AdditionalCost::Improvise", None),
    (Structure, "/AdditionalCost::Improvise", None),
    (Variant, "AdditionalCost::Delve", None),
    (Structure, "/AdditionalCost::Delve", None),
    (Variant, "StaticAbility::SpellsHave", None),
    (Structure, "/StaticAbility::SpellsHave", None),
    // Alternative costs left `AdditionalCost` for `AlternativeCost`; the
    // runtime cast slot renamed `AlternativeCost` to `CastAlternative`.
    (
        Variant,
        "AdditionalCost::Evoke",
        Some("AlternativeCost::Evoke"),
    ),
    (
        Structure,
        "/AdditionalCost::Evoke",
        Some("/AlternativeCost::Evoke"),
    ),
    (
        Variant,
        "AdditionalCost::Sneak",
        Some("AlternativeCost::Sneak"),
    ),
    (
        Structure,
        "/AdditionalCost::Sneak",
        Some("/AlternativeCost::Sneak"),
    ),
    (
        Variant,
        "AdditionalCost::WebSlinging",
        Some("AlternativeCost::WebSlinging"),
    ),
    (
        Structure,
        "/AdditionalCost::WebSlinging",
        Some("/AlternativeCost::WebSlinging"),
    ),
    (
        Variant,
        "AdditionalCost::Cleave",
        Some("AlternativeCost::Cleave"),
    ),
    (
        Structure,
        "/AdditionalCost::Cleave",
        Some("/AlternativeCost::Cleave"),
    ),
    (Variant, "AdditionalCost::AlternativeMana", None),
    (Structure, "/AdditionalCost::AlternativeMana", None),
    (Variant, "AdditionalCost::ExileFromHandAlternative", None),
    (Structure, "/AdditionalCost::ExileFromHandAlternative", None),
    (Field, "not_your_turn", None),
    (
        Variant,
        "AlternativeCost::Free",
        Some("CastAlternative::Free"),
    ),
    (
        Variant,
        "AlternativeCost::Permission",
        Some("CastAlternative::Permission"),
    ),
    (
        Variant,
        "AlternativeCost::Warp",
        Some("CastAlternative::Warp"),
    ),
    (Variant, "AlternativeCost::AlternativeMana", None),
    (Variant, "AlternativeCost::ExileFromHand", None),
    (Variant, "StaticAbility::CastFromHandWithoutManaCost", None),
    (
        Structure,
        "/StaticAbility::CastFromHandWithoutManaCost",
        None,
    ),
    (
        Variant,
        "StaticAbility::CastFromGraveyardRemovingCounters",
        None,
    ),
    (
        Structure,
        "/StaticAbility::CastFromGraveyardRemovingCounters",
        None,
    ),
    (Field, "max_mv", Some("max_mana_value")),
    (Field, "grant", None),
    (Variant, "LinkedGrant::AnyMana", None),
    (Structure, "/LinkedGrant::AnyMana", None),
    (Variant, "LinkedGrant::FlashAnyMana", None),
    (Variant, "LinkedGrant::WaterbendManaValue", None),
    (Field, "exile_instead_of_graveyard", None),
    (Field, "flashback", None),
    (
        Variant,
        "PlayWindow::ThisTurn",
        Some("PlayDuration::ThisTurn"),
    ),
    (
        Variant,
        "PlayWindow::ThroughYourNextTurn",
        Some("PlayDuration::ThroughYourNextTurn"),
    ),
    (
        Variant,
        "PlayWindow::WhileExiled",
        Some("PlayDuration::WhileInZone"),
    ),
    // One hand-size modifier carries the operation. Its numeric predecessor
    // supplies the learned vector for both the program and the effect record.
    (Variant, "StaticAbility::NoMaximumHandSize", None),
    (Variant, "StaticAbility::SetMaxHandSize", None),
    (Structure, "/StaticAbility::SetMaxHandSize", None),
    (Variant, "Modification::NoMaximumHandSize", None),
    (
        Variant,
        "Modification::ModifyMaxHandSize",
        Some("Modification::MaxHandSize"),
    ),
    (
        Structure,
        "/Modification::ModifyMaxHandSize",
        Some("/Modification::MaxHandSize"),
    ),
    (Variant, "Modification::PhasedOut", Some("Effect::PhaseOut")),
    (Variant, "Modification::ClassLevel", None),
    (Structure, "/Modification::ClassLevel", None),
    (Variant, "Modification::Harnessed", None),
    (Variant, "Modification::Suspected", None),
    (Variant, "Modification::Prepared", None),
    (Variant, "Modification::ModeChosen", None),
    (Structure, "/Modification::ModeChosen", None),
    // Crewing and saddling share one trigger.
    (
        Variant,
        "TriggerCondition::Crews",
        Some("TriggerCondition::CrewsOrSaddles"),
    ),
    (
        Structure,
        "/TriggerCondition::Crews",
        Some("/TriggerCondition::CrewsOrSaddles"),
    ),
    // One skip replacement owns steps, combat phases and extra turns.
    (
        Variant,
        "ReplacementEffect::SkipExtraTurn",
        Some("ReplacementEffect::Skip"),
    ),
    (
        Structure,
        "/ReplacementEffect::SkipExtraTurn",
        Some("/ReplacementEffect::Skip"),
    ),
    (
        Variant,
        "StaticAbility::SkipStep",
        Some("ReplacementEffect::Skip"),
    ),
    (
        Structure,
        "/StaticAbility::SkipStep",
        Some("/ReplacementEffect::Skip"),
    ),
    (
        Variant,
        "Modification::SkipsCombatPhasesNextTurn",
        Some("ReplacementEffect::Skip"),
    ),
    (
        Structure,
        "/Modification::SkipsCombatPhasesNextTurn",
        Some("/ReplacementEffect::Skip"),
    ),
    // `CastChoices.alternative` carries the web-slinging choice.
    (Field, "web_slinging", None),
    (Field, "web_slinging_index", None),
    // The one keyword question became a keyword-valued field.
    (Field, "has_flashback", Some("play_keyword")),
    (Variant, "Redirect::Exile", Some("ReplacementZone::Exile")),
    (
        Variant,
        "Redirect::OwnerLibrary",
        Some("ReplacementZone::OwnerLibrary"),
    ),
    (
        Structure,
        "/Redirect::OwnerLibrary",
        Some("/ReplacementZone::OwnerLibrary"),
    ),
    (
        Variant,
        "Modification::ExileIfWouldLeave",
        Some("ReplacementEffect::ExileInstead"),
    ),
    (
        Variant,
        "Modification::CantBeBlockedBy",
        Some("BlockRestriction::CantBeBlockedBy"),
    ),
    (
        Structure,
        "/Modification::CantBeBlockedBy",
        Some("/BlockRestriction::CantBeBlockedBy"),
    ),
    (
        Variant,
        "StaticAbility::CombatRule",
        Some("StaticAbility::CreatureRule"),
    ),
    (
        Structure,
        "/StaticAbility::CombatRule",
        Some("/StaticAbility::CreatureRule"),
    ),
    (
        Variant,
        "Modification::CombatRule",
        Some("Modification::CreatureRule"),
    ),
    (
        Structure,
        "/Modification::CombatRule",
        Some("/Modification::CreatureRule"),
    ),
    (
        Variant,
        "CombatRule::AttacksDespiteDefender",
        Some("CreatureRule::AttacksDespiteDefender"),
    ),
    (
        Variant,
        "CombatRule::AssignDamageWithToughnessWhenGreater",
        Some("CreatureRule::AssignDamageWithToughnessWhenGreater"),
    ),
    (
        Variant,
        "CombatRule::AssignDamageWithAbsolutePower",
        Some("CreatureRule::AssignDamageWithAbsolutePower"),
    ),
    (
        Variant,
        "CombatRule::StationWithToughnessWhenGreater",
        Some("CreatureRule::StationWithToughnessWhenGreater"),
    ),
    (
        Variant,
        "CombatRule::CrewSaddleWithToughness",
        Some("CreatureRule::CrewSaddleWithToughness"),
    ),
    (
        Variant,
        "CombatRule::CrewSaddlePowerBonus",
        Some("CreatureRule::CrewSaddlePowerBonus"),
    ),
    (
        Structure,
        "/CombatRule::CrewSaddlePowerBonus",
        Some("/CreatureRule::CrewSaddlePowerBonus"),
    ),
    // Delayed events and duplicate triggers became ordinary conditions.
    (
        Variant,
        "DelayedEvent::CreatureDies",
        Some("DelayedEvent::Whenever"),
    ),
    (
        Variant,
        "DelayedEvent::EndStep",
        Some("DelayedEvent::Whenever"),
    ),
    (
        Variant,
        "DelayedEvent::YouCastSpell",
        Some("DelayedEvent::Whenever"),
    ),
    (
        Variant,
        "DelayedEvent::TappedForMana",
        Some("DelayedEvent::Whenever"),
    ),
    (
        Variant,
        "DelayedEvent::Upkeep",
        Some("DelayedEvent::Whenever"),
    ),
    (
        Structure,
        "/DelayedEvent::EndStep",
        Some("/DelayedEvent::Whenever"),
    ),
    (
        Structure,
        "/DelayedEvent::YouCastSpell",
        Some("/DelayedEvent::Whenever"),
    ),
    (
        Structure,
        "/DelayedEvent::TappedForMana",
        Some("/DelayedEvent::Whenever"),
    ),
    (Field, "your_turn", None),
    (
        Variant,
        "TriggerCondition::SourceDealsDamage",
        Some("TriggerCondition::DealsDamage"),
    ),
    (
        Variant,
        "TriggerCondition::SourceDealsCombatDamage",
        Some("TriggerCondition::DealsDamage"),
    ),
    (
        Variant,
        "TriggerCondition::NoCounters",
        Some("TriggerCondition::State"),
    ),
    (
        Structure,
        "/TriggerCondition::NoCounters",
        Some("/TriggerCondition::State"),
    ),
];

pub const RECORDS: &[(&str, &str, Option<&str>)] = &[
    // The live record is `Modification::GrantStatic`, which has its own row.
    ("token", "Modification::ProtectionFromEverything", None),
    ("token", "Modification::ProtectionFromOpponents", None),
    ("token", "ReplacementEffect::SkipExtraTurn", None),
    ("token", "StaticAbility::SkipStep", None),
    (
        "token",
        "Modification::SkipsCombatPhasesNextTurn",
        Some("Modification::Skip"),
    ),
    (
        "token",
        "Modification::ExileIfWouldDie",
        Some("Modification::GraveyardInstead"),
    ),
    ("token", "Modification::PreventCombatDamage", None),
    ("token", "Modification::PreventDamageDealtBy", None),
    ("token", "Modification::PreventDamageTo", None),
    ("token", "Modification::DoubleDamageReceived", None),
    ("token", "Modification::CantBeCountered", None),
    ("token", "StaticAbility::AdditionalLandPlayEachPlayer", None),
    ("token", "StaticAbility::CantCast", None),
    ("token", "StaticAbility::EntersUntapped", None),
    ("token", "StaticAbility::StateBasedActionDoesntApply", None),
    ("token", "Modification::ControlChanged", None),
    ("token", "Modification::NoMaximumHandSize", None),
    (
        "token",
        "Modification::ModifyMaxHandSize",
        Some("Modification::MaxHandSize"),
    ),
    // MTG-612: an unnamed token is named for its subtypes plus "Token" (CR 111.4).
    ("name", "Ally", Some("Ally Token")),
    ("name", "Bat", Some("Bat Token")),
    ("name", "Bear", Some("Bear Token")),
    ("name", "Beast", Some("Beast Token")),
    ("name", "Cat", Some("Cat Token")),
    ("name", "Cat Beast", Some("Cat Beast Token")),
    ("name", "Clue", Some("Clue Token")),
    ("name", "Dog", Some("Dog Token")),
    ("name", "Dragon", Some("Dragon Token")),
    ("name", "Drake", Some("Drake Token")),
    ("name", "Dwarf Berserker", Some("Dwarf Berserker Token")),
    ("name", "Elemental", Some("Elemental Token")),
    ("name", "Elf", Some("Elf Token")),
    ("name", "Elf Warrior", Some("Elf Warrior Token")),
    ("name", "Faerie", Some("Faerie Token")),
    ("name", "Fish", Some("Fish Token")),
    ("name", "Food", Some("Food Token")),
    ("name", "Fractal", Some("Fractal Token")),
    ("name", "Goblin", Some("Goblin Token")),
    ("name", "Heartwood", Some("Heartwood Token")),
    ("name", "Human", Some("Human Token")),
    ("name", "Human Soldier", Some("Human Soldier Token")),
    ("name", "Illusion", Some("Illusion Token")),
    ("name", "Inkling", Some("Inkling Token")),
    ("name", "Insect", Some("Insect Token")),
    ("name", "Jace", Some("Jace Token")),
    ("name", "Knight", Some("Knight Token")),
    ("name", "Leviathan", Some("Leviathan Token")),
    ("name", "Monk", Some("Monk Token")),
    ("name", "Ninja", Some("Ninja Token")),
    ("name", "Phyrexian Goblin", Some("Phyrexian Goblin Token")),
    ("name", "Powerstone", Some("Powerstone Token")),
    ("name", "Rabbit", Some("Rabbit Token")),
    ("name", "Raccoon", Some("Raccoon Token")),
    ("name", "Rat", Some("Rat Token")),
    ("name", "Saproling", Some("Saproling Token")),
    ("name", "Soldier", Some("Soldier Token")),
    ("name", "Spirit", Some("Spirit Token")),
    ("name", "Treasure", Some("Treasure Token")),
    ("name", "Villain", Some("Villain Token")),
    ("name", "Zombie", Some("Zombie Token")),
    ("token", "Modification::PhasedOut", None),
    ("token", "Modification::ClassLevel", None),
    ("token", "Modification::Harnessed", None),
    ("token", "Modification::Suspected", None),
    ("token", "Modification::Prepared", None),
    ("token", "Modification::ModeChosen", None),
    (
        "token",
        "Modification::ExileIfWouldLeave",
        Some("Modification::ExileInstead"),
    ),
    (
        "token",
        "Modification::CantBeBlockedBy",
        Some("Modification::BlockRestriction"),
    ),
    (
        "token",
        "Modification::CombatRule",
        Some("Modification::CreatureRule"),
    ),
];

// MTG-504, pre-0.3.0. These symbols also had synthetic record-name keys.
// Keep this ledger independent of the live runtime projection's registrations.
const LEGACY_EXECUTION_TOKENS: &[(TokenKind, &str)] = &[
    (Field, "ability"),
    (Field, "actor"),
    (Field, "amounts"),
    (Field, "attacking"),
    (Field, "by"),
    (Field, "cause"),
    (Field, "combat"),
    (Field, "condition"),
    (Field, "copies"),
    (Field, "cost"),
    (Field, "definition"),
    (Field, "entry_counters"),
    (Field, "exile_instead_of_graveyard"),
    (Field, "expiry"),
    (Field, "face_down"),
    (Field, "flash_surcharge"),
    (Field, "flashback"),
    (Field, "free"),
    (Field, "from_prepared"),
    (Field, "gains"),
    (Field, "grantee"),
    (Field, "help"),
    (Field, "index"),
    (Field, "kicked"),
    (Field, "kind"),
    (Field, "mode"),
    (Field, "name"),
    (Field, "owner"),
    (Field, "play_lands"),
    (Field, "player"),
    (Field, "predicate"),
    (Field, "prepared"),
    (Field, "program"),
    (Field, "remaining"),
    (Field, "replaced"),
    (Field, "resolving"),
    (Field, "result"),
    (Field, "second_from_top"),
    (Field, "source"),
    (Field, "waterbend"),
    (Field, "x"),
    (Field, "zone"),
    (Structure, "/Bending::Air"),
    (Structure, "/Bending::Earth"),
    (Structure, "/Bending::Fire"),
    (Structure, "/Bending::Water"),
    (Structure, "/CardDefId"),
    (Structure, "/CastChoices"),
    (Structure, "/CopyEffect"),
    (Structure, "/CostComponent::Life"),
    (Structure, "/CostComponent::Mana"),
    (Structure, "/CounterProvenance"),
    (Structure, "/DamageTransform::Prevent"),
    (Structure, "/DamageTransform::PreventAll"),
    (Structure, "/Effect::CounterAbility"),
    (Structure, "/Effect::ExileNamed"),
    (Structure, "/Effect::GrantPlay"),
    (Structure, "/Effect::HaveAbilitiesOf"),
    (Structure, "/Effect::PlaceTargetInLibrary"),
    (Structure, "/Effect::RestoreController"),
    (Structure, "/Effect::SelectTargetRequirement"),
    (Structure, "/EffectiveTrigger"),
    (Structure, "/EntryChoice::CardName"),
    (Structure, "/EntryChoice::Color"),
    (Structure, "/EntryChoice::CreatureType"),
    (Structure, "/EventBinding::Bending"),
    (Structure, "/EventBinding::Combat"),
    (Structure, "/EventBinding::Countered"),
    (Structure, "/EventBinding::Created"),
    (Structure, "/EventBinding::Damage"),
    (Structure, "/EventBinding::Deaths"),
    (Structure, "/EventBinding::Destroyed"),
    (Structure, "/EventBinding::Discard"),
    (Structure, "/EventBinding::ExileLinked"),
    (Structure, "/EventBinding::LifeLost"),
    (Structure, "/EventBinding::None"),
    (Structure, "/EventBinding::OwnSacrifices"),
    (Structure, "/EventBinding::PlaceInLibrary"),
    (Structure, "/EventBinding::SacrificedBy"),
    (Structure, "/EventBinding::Shuffle"),
    (Structure, "/EventBinding::ThisWay"),
    (Structure, "/EventCause::Cost"),
    (Structure, "/EventCause::Effect"),
    (Structure, "/EventCause::TurnAction"),
    (Structure, "/GameEvent::LibrarySearched"),
    (Structure, "/GameEvent::Scried"),
    (Structure, "/GameEvent::Surveilled"),
    (Structure, "/Help"),
    (Structure, "/How::Discarded"),
    (Structure, "/How::Exiled"),
    (Structure, "/How::Returned"),
    (Structure, "/How::Sacrificed"),
    (Structure, "/How::Tapped"),
    (Structure, "/LibraryEnd::Bottom"),
    (Structure, "/LibraryEnd::Top"),
    (Structure, "/ManaExpiry::EndOfCombat"),
    (Structure, "/ManaExpiry::EndOfTurn"),
    (Structure, "/ManaExpiry::Step"),
    (Structure, "/ManaSpent"),
    (Structure, "/Modification::AddColors"),
    (Structure, "/Modification::AddTypes"),
    (Structure, "/Modification::ModeChosen"),
    (Structure, "/PlayGrantExtension"),
    (Structure, "/PlayerId"),
    (Structure, "/ReplacementEffect::AdventureExile"),
    (Structure, "/ReplacementEffect::DoubleDamageToController"),
    (Structure, "/ReplacementEffect::ExileInsteadOfGraveyard"),
    (Structure, "/ReplacementEffect::PreventCombatDamage"),
    (Structure, "/ReplacementEffect::PreventDamageToController"),
    (Structure, "/SpellProfile::BackFace"),
    (Structure, "/SpellProfile::Omen"),
    (Structure, "/SpendPredicate::ActivateCreatureSubtype"),
    (Structure, "/SpendPredicate::CastCreatureSubtype"),
    (Structure, "/TargetSpec::Ability"),
    (Structure, "/Toward::Alternative"),
    (Structure, "/Toward::Bargain"),
    (Structure, "/Toward::Convoke"),
    (Structure, "/Toward::Crew"),
    (Structure, "/Toward::Delve"),
    (Structure, "/Toward::Forage"),
    (Structure, "/Toward::Improvise"),
    (Structure, "/Toward::Printed"),
    (Structure, "/Toward::Saddle"),
    (Structure, "/Toward::Station"),
    (Structure, "/Toward::Waterbend"),
    (Structure, "/TriggerCondition::TappedForMana"),
    (Structure, "/ZoneSelection"),
    (Structure, "/ZoneType::Stack"),
    (Structure, "CardDefId"),
    (Structure, "CastChoices"),
    (Structure, "CopyEffect"),
    (Structure, "CounterProvenance"),
    (Structure, "EffectiveTrigger"),
    (Structure, "Help"),
    (Structure, "ManaSpent"),
    (Structure, "PlayGrantExtension"),
    (Structure, "PlayerId"),
    (Structure, "ZoneSelection"),
    (Text, "DamageEvent::Amount"),
    (Text, "X"),
    (Text, "ability"),
    (Text, "activation source"),
    (Text, "after selection"),
    (Text, "all"),
    (Text, "another damage step"),
    (Text, "applied replacements"),
    (Text, "assigned combat damage"),
    (Text, "attach to"),
    (Text, "attached at activation"),
    (Text, "attacked defender"),
    (Text, "batch"),
    (Text, "bind moved"),
    (Text, "bind result"),
    (Text, "caller frame"),
    (Text, "captured activation"),
    (Text, "cascade exiled"),
    (Text, "cascade mana value limit"),
    (Text, "cast choices"),
    (Text, "cast from exile"),
    (Text, "cast from graveyard"),
    (Text, "cast from hand"),
    (Text, "cast from library"),
    (Text, "cast predicate"),
    (Text, "choice"),
    (Text, "chosen creature type"),
    (Text, "chosen instruction"),
    (Text, "chosen object"),
    (Text, "chosen on entry"),
    (Text, "chosen to exile"),
    (Text, "combat damage source"),
    (Text, "commit completion event"),
    (Text, "contribution"),
    (Text, "controller"),
    (Text, "copy definition"),
    (Text, "copy exceptions"),
    (Text, "copy front face"),
    (Text, "cost sacrifice"),
    (Text, "counter on decline"),
    (Text, "counter placement"),
    (Text, "counter recipient"),
    (Text, "countered by"),
    (Text, "counters remaining"),
    (Text, "create tokens"),
    (Text, "created"),
    (Text, "creature type choice"),
    (Text, "creatures each player sacrifices"),
    (Text, "current characteristics"),
    (Text, "damage"),
    (Text, "damage source"),
    (Text, "damage target"),
    (Text, "damaged player"),
    (Text, "discard cause"),
    (Text, "discard controller"),
    (Text, "discard from hand"),
    (Text, "discard source"),
    (Text, "discards remaining"),
    (Text, "distinct name search"),
    (Text, "effect execution"),
    (Text, "end batch"),
    (Text, "end the turn"),
    (Text, "entering card"),
    (Text, "entering definition"),
    (Text, "enters attached to"),
    (Text, "enters back face up"),
    (Text, "enters face down"),
    (Text, "enters tapped"),
    (Text, "enters transformed"),
    (Text, "entry X"),
    (Text, "entry cast from"),
    (Text, "entry choice"),
    (Text, "entry controller"),
    (Text, "entry counters"),
    (Text, "event"),
    (Text, "event ordinal"),
    (Text, "excess damage"),
    (Text, "excluded"),
    (Text, "execution holder"),
    (Text, "exile choice"),
    (Text, "exile instants and sorceries"),
    (Text, "exiled with"),
    (Text, "face-down pile size"),
    (Text, "face-up pile"),
    (Text, "finish ability"),
    (Text, "finish spell"),
    (Text, "finish state-based actions"),
    (Text, "first-strike participant"),
    (Text, "grant index"),
    (Text, "grantor"),
    (Text, "graveyard choices remaining"),
    (Text, "if declined"),
    (Text, "if none selected"),
    (Text, "if paid"),
    (Text, "inherited definition"),
    (Text, "inspected"),
    (Text, "instructions"),
    (Text, "iteration instructions"),
    (Text, "kept creature"),
    (Text, "kept on top"),
    (Text, "kept permanent"),
    (Text, "land choices remaining"),
    (Text, "last blocker"),
    (Text, "last known attachment"),
    (Text, "last known attacking"),
    (Text, "last known characteristics"),
    (Text, "last known creature"),
    (Text, "last known definition"),
    (Text, "last known in combat"),
    (Text, "last known kicker"),
    (Text, "last known land"),
    (Text, "last known spell"),
    (Text, "last known spell profile"),
    (Text, "last known tapped"),
    (Text, "legend group"),
    (Text, "legends kept"),
    (Text, "library end"),
    (Text, "library order"),
    (Text, "life change"),
    (Text, "life lost this way"),
    (Text, "life paid"),
    (Text, "linked exile"),
    (Text, "linked return"),
    (Text, "linked source"),
    (Text, "mana spent"),
    (Text, "maximum total power"),
    (Text, "may copy"),
    (Text, "meld component"),
    (Text, "minimum assignment"),
    (Text, "mode"),
    (Text, "moved"),
    (Text, "moving object"),
    (Text, "named search"),
    (Text, "new target"),
    (Text, "normal combat damage"),
    (Text, "once each turn ability"),
    (Text, "once each turn source"),
    (Text, "ordered prefix"),
    (Text, "paid activation"),
    (Text, "paid announcement"),
    (Text, "paid by"),
    (Text, "paid source"),
    (Text, "paid spell"),
    (Text, "pay casting costs"),
    (Text, "payer"),
    (Text, "permanents each player sacrifices"),
    (Text, "placed on bottom"),
    (Text, "placement"),
    (Text, "pre-event object"),
    (Text, "quota type"),
    (Text, "remaining"),
    (Text, "remaining instructions"),
    (Text, "remaining iteration subjects"),
    (Text, "remaining payment"),
    (Text, "remaining target"),
    (Text, "replacement"),
    (Text, "replacement option"),
    (Text, "replacement source"),
    (Text, "resolving controller"),
    (Text, "resume discard payment"),
    (Text, "retarget"),
    (Text, "retargeted stack object"),
    (Text, "return"),
    (Text, "revealed lands"),
    (Text, "sacrificed object"),
    (Text, "sacrificing player"),
    (Text, "saved decision"),
    (Text, "selected"),
    (Text, "selected distinct names"),
    (Text, "selected for graveyard"),
    (Text, "selected lands"),
    (Text, "selected so far"),
    (Text, "selection"),
    (Text, "selection domain"),
    (Text, "selection limits"),
    (Text, "shuffle library after move"),
    (Text, "snapshot"),
    (Text, "source after cost"),
    (Text, "source transforms"),
    (Text, "spell"),
    (Text, "spell mana value limit"),
    (Text, "spending option"),
    (Text, "target"),
    (Text, "target clauses"),
    (Text, "target divisions"),
    (Text, "target eligibility"),
    (Text, "target shares"),
    (Text, "this way"),
    (Text, "token definition"),
    (Text, "triggering player"),
    (Text, "turn action"),
    (Text, "turn face up"),
    (Text, "waterbend contributions"),
    (Text, "you control a Wizard permanent"),
    (Text, "zone move"),
    (Variant, "Bending::Air"),
    (Variant, "Bending::Earth"),
    (Variant, "Bending::Fire"),
    (Variant, "Bending::Water"),
    (Variant, "CostComponent::Discard"),
    (Variant, "CostComponent::Life"),
    (Variant, "CostComponent::Mana"),
    (Variant, "DamageKind::Combat"),
    (Variant, "DamageRecipientFilter::Any"),
    (Variant, "DamageTransform::Prevent"),
    (Variant, "DamageTransform::PreventAll"),
    (Variant, "Effect::CounterAbility"),
    (Variant, "Effect::ExileNamed"),
    (Variant, "Effect::GrantPlay"),
    (Variant, "Effect::HaveAbilitiesOf"),
    (Variant, "Effect::PlaceTargetInLibrary"),
    (Variant, "Effect::RestoreController"),
    (Variant, "Effect::SelectTargetRequirement"),
    (Variant, "EntryChoice::CardName"),
    (Variant, "EntryChoice::Color"),
    (Variant, "EntryChoice::CreatureType"),
    (Variant, "EventBinding::Bending"),
    (Variant, "EventBinding::Combat"),
    (Variant, "EventBinding::Countered"),
    (Variant, "EventBinding::Created"),
    (Variant, "EventBinding::Damage"),
    (Variant, "EventBinding::Deaths"),
    (Variant, "EventBinding::Destroyed"),
    (Variant, "EventBinding::Discard"),
    (Variant, "EventBinding::ExileLinked"),
    (Variant, "EventBinding::LifeLost"),
    (Variant, "EventBinding::None"),
    (Variant, "EventBinding::OwnSacrifices"),
    (Variant, "EventBinding::PlaceInLibrary"),
    (Variant, "EventBinding::SacrificedBy"),
    (Variant, "EventBinding::Shuffle"),
    (Variant, "EventBinding::ThisWay"),
    (Variant, "EventCause::Cost"),
    (Variant, "EventCause::Effect"),
    (Variant, "EventCause::TurnAction"),
    (Variant, "GameEvent::LibrarySearched"),
    (Variant, "GameEvent::Scried"),
    (Variant, "GameEvent::Surveilled"),
    (Variant, "How::Discarded"),
    (Variant, "How::Exiled"),
    (Variant, "How::Returned"),
    (Variant, "How::Sacrificed"),
    (Variant, "How::Tapped"),
    (Variant, "LibraryEnd::Bottom"),
    (Variant, "LibraryEnd::Top"),
    (Variant, "LoyaltyCost::MinusX"),
    (Variant, "ManaExpiry::EndOfCombat"),
    (Variant, "ManaExpiry::EndOfTurn"),
    (Variant, "ManaExpiry::Step"),
    (Variant, "ReplacementEffect::AdventureExile"),
    (Variant, "ReplacementEffect::DoubleDamageToController"),
    (Variant, "ReplacementEffect::ExileInsteadOfGraveyard"),
    (Variant, "ReplacementEffect::PreventCombatDamage"),
    (Variant, "ReplacementEffect::PreventDamageToController"),
    (Variant, "SpellProfile::BackFace"),
    (Variant, "SpellProfile::Omen"),
    (Variant, "SpendPredicate::ActivateCreatureSubtype"),
    (Variant, "SpendPredicate::CastCreatureSubtype"),
    (Variant, "TargetSpec::Ability"),
    (Variant, "Toward::Alternative"),
    (Variant, "Toward::Bargain"),
    (Variant, "Toward::Convoke"),
    (Variant, "Toward::Crew"),
    (Variant, "Toward::Delve"),
    (Variant, "Toward::Forage"),
    (Variant, "Toward::Improvise"),
    (Variant, "Toward::Printed"),
    (Variant, "Toward::Saddle"),
    (Variant, "Toward::Station"),
    (Variant, "Toward::Waterbend"),
    (Variant, "TriggerCondition::TappedForMana"),
    (Variant, "ZoneType::Stack"),
];

// These name rows retain their learned vectors by name after their unused
// program-token keys retire.
const LEGACY_DECISION_MEMORY_TOKENS: &[&str] = &[
    "DecisionMemory::Ability",
    "DecisionMemory::Attacking",
    "DecisionMemory::Blocking",
    "DecisionMemory::BoardCounts",
    "DecisionMemory::Choice",
    "DecisionMemory::ChooseMode",
    "DecisionMemory::ChooseTarget",
    "DecisionMemory::DeclareAttacker",
    "DecisionMemory::DeclareBlocker",
    "DecisionMemory::Declared",
    "DecisionMemory::DeclineChoice",
    "DecisionMemory::Definition",
    "DecisionMemory::Discard",
    "DecisionMemory::Foretell",
    "DecisionMemory::Hand",
    "DecisionMemory::Learn",
    "DecisionMemory::LearnDiscard",
    "DecisionMemory::LearnTakeLesson",
    "DecisionMemory::LegendRule",
    "DecisionMemory::Life",
    "DecisionMemory::LookAndSelect",
    "DecisionMemory::Mana",
    "DecisionMemory::Modal",
    "DecisionMemory::Mode",
    "DecisionMemory::Named",
    "DecisionMemory::OrderTriggers",
    "DecisionMemory::PassPriority",
    "DecisionMemory::PayCost",
    "DecisionMemory::PayOrNot",
    "DecisionMemory::Power",
    "DecisionMemory::Priority",
    "DecisionMemory::PriorityActivateAbility",
    "DecisionMemory::PriorityCastSpell",
    "DecisionMemory::PriorityPlayLand",
    "DecisionMemory::Program",
    "DecisionMemory::Ready",
    "DecisionMemory::Role",
    "DecisionMemory::Scry",
    "DecisionMemory::SelectCard",
    "DecisionMemory::TapForCost",
    "DecisionMemory::Tapped",
    "DecisionMemory::Toughness",
    "DecisionMemory::TurnFaceUp",
    "DecisionMemory::Waterbend",
];

pub fn token_renames() -> impl Iterator<Item = (TokenKind, &'static str, Option<&'static str>)> {
    TOKENS.iter().copied().chain(
        LEGACY_DECISION_MEMORY_TOKENS
            .iter()
            .map(|name| (Variant, *name, None)),
    )
}

pub fn record_renames() -> Vec<(&'static str, String, Option<&'static str>)> {
    let names: BTreeSet<_> = LEGACY_EXECUTION_TOKENS
        .iter()
        .copied()
        .chain(content_names().iter().map(|name| (Text, name.as_str())))
        .chain(
            RECORDS
                .iter()
                .filter(|&&(namespace, ..)| namespace == "name")
                .map(|&(_, old, _)| (Text, old)),
        )
        .map(|(kind, name)| format!("execution/{}/{name}", kind as u16))
        .collect();
    RECORDS
        .iter()
        .map(|&(namespace, old, successor)| (namespace, old.to_owned(), successor))
        .chain(names.into_iter().map(|name| ("token", name, None)))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::{
        agent::{
            decision_memory::decision_memory_names,
            record_vocabulary::{record_names, RecordNamespace, PROGRAM_VOCABULARY},
        },
        cards::tokens::name_value,
    };

    #[test]
    fn each_historical_token_has_one_disposition_and_renames_resolve() {
        let mut classified = HashSet::new();
        for (kind, old, successor) in token_renames() {
            assert!(classified.insert((kind as u16, name_value(old))), "{old}");
            if let Some(new) = successor {
                let key = (kind as u16, name_value(new));
                assert!(PROGRAM_VOCABULARY.contains(&key), "{old} -> {new}");
            }
        }
    }

    #[test]
    fn resolution_choices_while_wrappers_and_announced_modes_carry_their_rows() {
        for (old, new) in [
            ("TriggerCondition::ActiveIf", "TriggerCondition::While"),
            (
                "TriggerCondition::WhileSourceAttacking",
                "TriggerCondition::While",
            ),
            ("Effect::TriggerModes", "Program::Modes"),
            ("TriggerProgram::Modes", "Program::Modes"),
            ("Effect::Modal", "Effect::ChooseOne"),
            ("PlayerSelector::Owner", "EntersUnder::Owner"),
        ] {
            assert!(
                token_renames().any(|entry| entry == (Variant, old, Some(new))),
                "{old}"
            );
        }
    }

    #[test]
    fn waterbend_and_teamwork_additional_costs_retire_into_optional_payments() {
        for old in [
            "AdditionalCost::Waterbend",
            "/AdditionalCost::Waterbend",
            "AdditionalCost::Teamwork",
            "/AdditionalCost::Teamwork",
        ] {
            let kind = if old.starts_with('/') {
                Structure
            } else {
                Variant
            };
            assert!(
                token_renames().any(|entry| entry == (kind, old, None)),
                "{old}"
            );
            assert!(
                !PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))),
                "{old}"
            );
        }
    }

    #[test]
    fn player_effect_tokens_fold_into_the_live_mixed_recipient_verbs() {
        for (kind, old, new) in [
            (Variant, "Effect::DealDamageToPlayer", "Effect::DealDamage"),
            (
                Structure,
                "/Effect::DealDamageToPlayer",
                "/Effect::DealDamage",
            ),
            (Variant, "Effect::GivePlayerCounters", "Effect::PutCounters"),
            (
                Structure,
                "/Effect::GivePlayerCounters",
                "/Effect::PutCounters",
            ),
        ] {
            assert!(token_renames().any(|entry| entry == (kind, old, Some(new))));
            assert!(!PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))));
        }
    }

    #[test]
    fn folded_player_selectors_retire_to_players_in_preference_order() {
        let successor = "ObjectSelector::Players";
        let predecessors: Vec<_> = token_renames()
            .filter_map(|(kind, name, new)| (new == Some(successor)).then_some((kind, name)))
            .collect();
        assert_eq!(
            predecessors,
            [
                (Variant, "ObjectSelector::You"),
                (Variant, "ObjectSelector::TriggeringPlayer"),
            ],
        );
        for (kind, name) in predecessors {
            assert!(!PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(name))));
        }
    }

    #[test]
    fn folded_player_zones_retire_to_zone_of_in_preference_order() {
        let successor = "ObjectSelector::ZoneOf";
        let predecessors: Vec<_> = token_renames()
            .filter_map(|(kind, name, new)| (new == Some(successor)).then_some((kind, name)))
            .collect();
        assert_eq!(
            predecessors,
            [
                (Variant, "ObjectSelector::TargetPlayersZone"),
                (Variant, "ObjectSelector::ClausePlayersZone"),
            ],
        );
        for (kind, name) in [
            (Structure, "/ObjectSelector::TargetPlayersZone"),
            (Structure, "/ObjectSelector::ClausePlayersZone"),
        ]
        .into_iter()
        .chain(predecessors)
        {
            assert!(!PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(name))));
        }
    }

    #[test]
    fn folded_restrictions_keep_record_names_and_use_canonical_program_tokens() {
        let records = record_names();
        for rule in crate::state::card::Restriction::ALL {
            let name = format!("Modification::{}", rule.name());
            assert!(!PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value(&name))));
            let fact = records.iter().find(|record| record.name == name).unwrap();
            let token = (
                Variant as u16,
                name_value(&format!("Restriction::{}", rule.name())),
            );
            assert_eq!(
                fact.token,
                (rule == crate::state::card::Restriction::MustBeBlockedByAllAble).then_some(token),
            );
            assert!(PROGRAM_VOCABULARY.contains(&token));
        }
    }

    #[test]
    fn cast_from_exiled_vectors_carry_over_to_cast_from_objects() {
        for (kind, old, new) in [
            (Variant, "CastFrom::Exiled", "CastFrom::Objects"),
            (Structure, "/CastFrom::Exiled", "/CastFrom::Objects"),
        ] {
            assert!(!PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))));
            assert!(token_renames().any(|entry| entry == (kind, old, Some(new))));
        }
    }

    #[test]
    fn target_damage_condition_retires_without_reassigning_its_checkpoint_row() {
        let old = "Condition::TargetDealtDamageThisTurn";
        assert!(!PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value(old))));
        assert!(token_renames().any(|entry| entry == (Variant, old, None)));
    }

    #[test]
    fn composed_conditions_keep_retired_checkpoint_tokens_classified() {
        for (kind, old, successor) in [
            (Variant, "Condition::AttachedMatches", None),
            (Structure, "/Condition::AttachedMatches", None),
            (Variant, "Condition::AttachedToYours", None),
            (Structure, "/Condition::AttachedToYours", None),
            (Variant, "Condition::DealtNoncombatDamage", None),
            (Structure, "/Condition::DealtNoncombatDamage", None),
            (Variant, "Condition::LandEnteredThisTurn", None),
            (Variant, "Condition::AttackedWithThisTurn", None),
            (
                Structure,
                "/Condition::AttackedWithThisTurn",
                Some("/Condition::AttackedThisTurn"),
            ),
            (Variant, "Condition::TargetControlledByYou", None),
            (Variant, "Condition::TargetIsSource", None),
        ] {
            assert!(
                token_renames().any(|entry| entry == (kind, old, successor)),
                "{old}"
            );
            assert!(
                !PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))),
                "{old}"
            );
        }
    }

    #[test]
    fn turn_history_and_player_protection_variants_keep_checkpoint_dispositions() {
        for (kind, old, successor) in [
            (Variant, "Condition::PermanentsEnteredThisTurnAtLeast", None),
            (
                Structure,
                "/Condition::PermanentsEnteredThisTurnAtLeast",
                None,
            ),
            (
                Variant,
                "PlayerQuantity::CreaturesAttackedThisTurn",
                Some("EffectValue::AttackedThisTurn"),
            ),
            (
                Variant,
                "Modification::ProtectionFromEverything",
                Some("StaticAbility::Protection"),
            ),
            (
                Variant,
                "Modification::ProtectionFromOpponents",
                Some("StaticAbility::Protection"),
            ),
        ] {
            assert!(
                token_renames().any(|entry| entry == (kind, old, successor)),
                "{old}"
            );
            assert!(
                !PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))),
                "{old}"
            );
        }
        for old in [
            "Modification::ProtectionFromEverything",
            "Modification::ProtectionFromOpponents",
        ] {
            assert!(record_renames()
                .iter()
                .any(|(namespace, name, successor)| *namespace == "token"
                    && name == old
                    && successor.is_none()));
        }
    }

    #[test]
    fn exact_source_retires_without_reassigning_the_live_this_token() {
        let old = "ObjectSelector::ExactSource";
        let live = "ObjectSelector::This";
        assert!(!PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value(old))));
        assert!(PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value(live))));
        assert!(token_renames().any(|entry| entry == (Variant, old, None)));
        assert!(token_renames().all(|(_, name, successor)| name != live && successor != Some(live)));
    }

    #[test]
    fn retired_object_clause_tokens_keep_their_checkpoint_dispositions() {
        for (kind, old, successor) in [
            (Variant, "Scope::Permanents", None),
            (Structure, "/Scope::Permanents", None),
            (
                Variant,
                "Scope::TargetPlayerControls",
                Some("BoundController::TargetPlayer"),
            ),
            (
                Variant,
                "Scope::ChosenPlayerControls",
                Some("BoundController::ChosenPlayer"),
            ),
            (
                Variant,
                "Scope::DamagedBySourceInCombat",
                Some("BoundController::DamagedBySourceInCombat"),
            ),
            (Variant, "ObjectSelector::ZoneMatching", None),
            (Structure, "/ObjectSelector::ZoneMatching", None),
            (Field, "ability_kind", None),
        ] {
            assert!(
                !PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))),
                "{old}"
            );
            assert!(
                token_renames().any(|entry| entry == (kind, old, successor)),
                "{old}"
            );
        }
    }

    #[test]
    fn retired_entry_and_graveyard_tokens_keep_their_checkpoint_dispositions() {
        for old in [
            (Variant, "StaticAbility::EntersTapped"),
            (Structure, "/StaticAbility::EntersTapped"),
            (Variant, "EntersUnder::AnyPlayer"),
            (Variant, "EntersUnder::Opponent"),
            (Variant, "GraveyardMover::OwnedBy"),
            (Structure, "/GraveyardMover::OwnedBy"),
        ] {
            assert!(
                !PROGRAM_VOCABULARY.contains(&(old.0 as u16, name_value(old.1))),
                "{}",
                old.1
            );
            assert!(
                token_renames().any(|entry| entry == (old.0, old.1, None)),
                "{}",
                old.1
            );
        }
        assert!(token_renames().any(|entry| {
            entry
                == (
                    Variant,
                    "EntersUnder::EnchantedPlayer",
                    Some("EntryScope::EnchantedPlayer"),
                )
        }));
        for live in [
            (Structure, "/ReplacementEffect::EntersTapped"),
            (Structure, "/EntryScope::EnchantedPlayer"),
            (Field, "include_tokens"),
        ] {
            assert!(
                PROGRAM_VOCABULARY.contains(&(live.0 as u16, name_value(live.1))),
                "{}",
                live.1
            );
        }
    }

    #[test]
    fn retired_damage_scope_tokens_keep_their_checkpoint_dispositions() {
        for (kind, name) in [
            (Structure, "DamageSource"),
            (Structure, "/DamageSource"),
            (Structure, "DamageRecipient"),
            (Structure, "/DamageRecipient"),
            (Field, "this"),
            (Field, "attached"),
            (Field, "except_source"),
        ] {
            assert!(
                !PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(name))),
                "{name}"
            );
            assert!(
                token_renames().any(|entry| entry == (kind, name, None)),
                "{name}"
            );
        }
    }

    #[test]
    fn retired_transform_source_and_live_equip_keep_checkpoint_dispositions() {
        assert!(
            !PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value("Effect::TransformSource")))
        );
        assert!(PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value("Effect::Transform"))));
        assert!(token_renames().any(|entry| {
            entry
                == (
                    Variant,
                    "Effect::TransformSource",
                    Some("Effect::Transform"),
                )
        }));
        // CostSubject::Activated/ThisActivated retired `equip`, but
        // ActivatedAbilityDefinition::equip and SpendPredicate::Activated::equip
        // still serialize `(Field, "equip")`, so v11 checkpoints bind it live.
        assert!(PROGRAM_VOCABULARY.contains(&(Field as u16, name_value("equip"))));
    }

    #[test]
    fn own_mana_cost_is_a_new_play_permission_token() {
        let name = "PlayCost::OwnManaCost";
        assert!(PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value(name))));
        assert!(token_renames().all(|(_, old, successor)| old != name && successor != Some(name)));
    }

    #[test]
    fn each_historical_record_has_one_disposition_and_renames_resolve() {
        let records: HashSet<_> = record_names()
            .into_iter()
            .map(|record| (record.namespace.as_str(), record.value))
            .chain(
                decision_memory_names()
                    .into_iter()
                    .map(|(_, value)| (RecordNamespace::Token.as_str(), value)),
            )
            .collect();
        let mut classified = HashSet::new();
        let mut successors = HashSet::new();
        for (namespace, old, successor) in record_renames() {
            assert!(classified.insert((namespace, name_value(&old))), "{old}");
            if let Some(new) = successor {
                let key = (namespace, name_value(new));
                assert!(records.contains(&key), "{old} -> {new}");
                assert!(
                    successors.insert(key),
                    "duplicate successor: {old} -> {new}"
                );
            }
        }
    }

    #[test]
    fn legacy_execution_tokens_are_live_or_classified() {
        let retired: HashSet<_> = token_renames()
            .map(|(kind, name, _)| (kind as u16, name))
            .collect();
        for &(kind, name) in LEGACY_EXECUTION_TOKENS {
            let kind_id = kind as u16;
            assert!(
                PROGRAM_VOCABULARY.contains(&(kind_id, name_value(name)))
                    || retired.contains(&(kind_id, name)),
                "unclassified legacy token: {kind:?} {name}"
            );
        }
    }

    #[test]
    fn retired_creature_subtype_predicates_keep_both_checkpoint_keys() {
        let records = record_renames();
        for (kind, name) in [
            (Variant, "SpendPredicate::ActivateCreatureSubtype"),
            (Structure, "/SpendPredicate::ActivateCreatureSubtype"),
            (Variant, "SpendPredicate::CastCreatureSubtype"),
            (Structure, "/SpendPredicate::CastCreatureSubtype"),
        ] {
            assert!(!PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(name))));
            assert!(token_renames().any(|entry| entry == (kind, name, None)));
            assert!(records.contains(&(
                "token",
                format!("execution/{}/{name}", kind as u16),
                None
            )));
        }
    }

    #[test]
    fn legacy_keys_are_classified_after_their_registrations_are_gone() {
        let old = "kept creature";
        let memory = "DecisionMemory::Priority";
        assert!(!PROGRAM_VOCABULARY.contains(&(Text as u16, name_value(old))));
        assert!(!PROGRAM_VOCABULARY.contains(&(Variant as u16, name_value(memory))));
        assert!(token_renames().any(|entry| entry == (Text, old, None)));
        assert!(token_renames().any(|entry| entry == (Variant, memory, None)));

        let records = record_names();
        let retirements = record_renames();
        for synthetic in [
            "execution/6/kept creature",
            "execution/6/effect execution",
            "execution/6/you control a Wizard permanent",
        ] {
            assert!(records.iter().all(|record| record.name != synthetic));
            assert!(retirements
                .iter()
                .any(|(space, name, successor)| *space == "token"
                    && name == synthetic
                    && successor.is_none()));
        }
    }

    #[test]
    fn unified_replacement_and_creature_rule_names_keep_their_learned_vectors() {
        for (old, new) in [
            ("Redirect::Exile", "ReplacementZone::Exile"),
            (
                "Modification::ExileIfWouldLeave",
                "ReplacementEffect::ExileInstead",
            ),
            (
                "Modification::CantBeBlockedBy",
                "BlockRestriction::CantBeBlockedBy",
            ),
            (
                "CombatRule::CrewSaddlePowerBonus",
                "CreatureRule::CrewSaddlePowerBonus",
            ),
        ] {
            assert!(token_renames().any(|entry| entry == (Variant, old, Some(new))));
        }
        assert!(record_renames()
            .iter()
            .any(|(space, old, new)| *space == "token"
                && old == "Modification::CombatRule"
                && *new == Some("Modification::CreatureRule")));
    }

    #[test]
    fn unnamed_token_names_carry_their_learned_vectors_to_the_token_name() {
        let records = record_names();
        let renames = record_renames();
        for (old, new) in [("Ally", "Ally Token"), ("Elf Warrior", "Elf Warrior Token")] {
            assert!(records
                .iter()
                .all(|r| !(r.namespace == RecordNamespace::Name && r.name == old)));
            assert!(records
                .iter()
                .any(|r| r.namespace == RecordNamespace::Name && r.name == new));
            assert!(renames
                .iter()
                .any(|(space, name, successor)| *space == "name"
                    && name == old
                    && *successor == Some(new)));
            let synthetic = format!("execution/6/{old}");
            assert!(renames
                .iter()
                .any(|(space, name, successor)| *space == "token"
                    && *name == synthetic
                    && successor.is_none()));
        }
        assert!(
            token_renames().any(|entry| entry == (Text, "Elf Warrior", Some("Elf Warrior Token")))
        );
    }

    #[test]
    fn alternative_cost_tokens_keep_their_checkpoint_dispositions() {
        for (kind, old, successor) in [
            (
                Variant,
                "AdditionalCost::Evoke",
                Some("AlternativeCost::Evoke"),
            ),
            (
                Structure,
                "/AdditionalCost::Evoke",
                Some("/AlternativeCost::Evoke"),
            ),
            (
                Variant,
                "AdditionalCost::Sneak",
                Some("AlternativeCost::Sneak"),
            ),
            (
                Structure,
                "/AdditionalCost::Sneak",
                Some("/AlternativeCost::Sneak"),
            ),
            (
                Variant,
                "AdditionalCost::WebSlinging",
                Some("AlternativeCost::WebSlinging"),
            ),
            (
                Structure,
                "/AdditionalCost::WebSlinging",
                Some("/AlternativeCost::WebSlinging"),
            ),
            (
                Variant,
                "AdditionalCost::Cleave",
                Some("AlternativeCost::Cleave"),
            ),
            (
                Structure,
                "/AdditionalCost::Cleave",
                Some("/AlternativeCost::Cleave"),
            ),
            (Variant, "AdditionalCost::AlternativeMana", None),
            (Structure, "/AdditionalCost::AlternativeMana", None),
            (Variant, "AdditionalCost::ExileFromHandAlternative", None),
            (Structure, "/AdditionalCost::ExileFromHandAlternative", None),
            (Field, "not_your_turn", None),
            (
                Variant,
                "AlternativeCost::Free",
                Some("CastAlternative::Free"),
            ),
            (
                Variant,
                "AlternativeCost::Permission",
                Some("CastAlternative::Permission"),
            ),
            (
                Variant,
                "AlternativeCost::Warp",
                Some("CastAlternative::Warp"),
            ),
            (Variant, "AlternativeCost::AlternativeMana", None),
            (Variant, "AlternativeCost::ExileFromHand", None),
        ] {
            assert!(
                !PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))),
                "{old}"
            );
            assert!(
                token_renames().any(|entry| entry == (kind, old, successor)),
                "{old}"
            );
        }
    }

    #[test]
    fn folded_trigger_tokens_keep_their_checkpoint_dispositions() {
        for (kind, old, successor) in [
            (
                Variant,
                "DelayedEvent::CreatureDies",
                Some("DelayedEvent::Whenever"),
            ),
            (
                Variant,
                "DelayedEvent::EndStep",
                Some("DelayedEvent::Whenever"),
            ),
            (
                Variant,
                "DelayedEvent::YouCastSpell",
                Some("DelayedEvent::Whenever"),
            ),
            (
                Variant,
                "DelayedEvent::TappedForMana",
                Some("DelayedEvent::Whenever"),
            ),
            (
                Variant,
                "DelayedEvent::Upkeep",
                Some("DelayedEvent::Whenever"),
            ),
            (
                Structure,
                "/DelayedEvent::EndStep",
                Some("/DelayedEvent::Whenever"),
            ),
            (
                Structure,
                "/DelayedEvent::YouCastSpell",
                Some("/DelayedEvent::Whenever"),
            ),
            (
                Structure,
                "/DelayedEvent::TappedForMana",
                Some("/DelayedEvent::Whenever"),
            ),
            (Field, "your_turn", None),
            (
                Variant,
                "TriggerCondition::SourceDealsDamage",
                Some("TriggerCondition::DealsDamage"),
            ),
            (
                Variant,
                "TriggerCondition::SourceDealsCombatDamage",
                Some("TriggerCondition::DealsDamage"),
            ),
            (
                Variant,
                "TriggerCondition::NoCounters",
                Some("TriggerCondition::State"),
            ),
            (
                Structure,
                "/TriggerCondition::NoCounters",
                Some("/TriggerCondition::State"),
            ),
        ] {
            assert!(
                !PROGRAM_VOCABULARY.contains(&(kind as u16, name_value(old))),
                "{old}"
            );
            assert!(
                token_renames().any(|entry| entry == (kind, old, successor)),
                "{old}"
            );
        }
    }
}
