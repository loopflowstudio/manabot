// effect.rs
// Continuous effects from resolving spells and abilities (CR 611), as
// records on `GameState::effects`.
//
// A card applies one by composing a closed vocabulary: what it modifies
// (`Modification`, grouped by CR 613 layer), whom (`Affected`) and how long
// (`EffectDuration`). Adding cards adds records, never engine fields; a new
// mechanic adds a variant here, and the exhaustive observability guard then
// requires its tensor, token and LLM-text encoding.
//
// Static abilities are not recorded: they stay derived from the permanents
// that have them and join the same layer application with the permanent's
// own timestamp (`Permanent::timestamp`, CR 613.7a/d/e). `flow/statics.rs`
// applies both by layer, then by timestamp. Expiry is one function per
// boundary in `flow/effects.rs`.
//
// Entry copies are part of an object's form. Duration-limited copies are
// layer-1 records. Both retain the root and exceptions of the copied form.

use std::{collections::BTreeMap, sync::Arc};

use super::{
    ability::{Ability, DamageKind, EffectValue},
    card::{
        ActivatedAbilityDefinition, ActivationZone, CardDefId, CardType, DamageSource, Keywords,
        PrintedCharacteristics, ReplacementEffect, Restriction, StaticAbility,
    },
    cost_modification::{CostChange, ManaAmount},
    game_object::{CopiableValues, ObjectId, PlayerId, Timestamp},
    mana::{Color, Colors},
};

/// How a continuous effect changes a player's maximum hand size (CR 402.2).
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum MaxHandSize {
    Set(u8),
    Adjust(i32),
    Unlimited,
}

/// What a continuous effect changes. `N` is the type of its P/T amounts:
/// `EffectValue` for a static ability (read in its layer, CR 613.4) or a
/// resolving instruction (locked as it resolves, CR 608.2h), and `i32` for
/// the resulting record.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    strum::IntoStaticStr,
    strum::VariantNames,
    crate::walk::Walk,
)]
#[strum(const_into_str)]
pub enum Modification<N = i32> {
    /// Layer 1 copy values fixed when the effect resolves (CR 707.2).
    #[author(runtime)]
    Copy(std::sync::Arc<super::game_object::CopiableValues>),
    /// A state-based action is ignored for the affected permanent, or for
    /// permanents the affected player controls.
    StateBasedActionDoesntApply(super::card::StateBasedAction),
    /// Layer 1 name replacement (CR 613.1a, 201.2): "named [name]". The
    /// permanent loses every other name.
    SetName(String),
    /// Replace creature subtypes, retaining land/artifact/enchantment types.
    SetCreatureTypes(Vec<String>),
    /// Add card types without replacing existing ones.
    AddTypes(Vec<CardType>),
    /// Layer 4 (CR 613.1d): the permanent loses these card types ("isn't a
    /// creature"). Its subtypes of a lost type go with it (CR 205.1a).
    RemoveTypes(Vec<CardType>),
    /// Replace card types and subtypes ("is a land ...").
    SetTypes {
        types: Vec<CardType>,
        subtypes: Vec<String>,
    },
    /// Layer 5 color replacement or addition.
    SetColors(Colors),
    AddColors(Colors),
    /// Layer 5: the color the source's "as enters, choose a color" chose
    /// (Shimmerwilds Growth: "Enchanted land is the chosen color").
    SetChosenColor,
    /// Layer 5: the chosen color added to the colors an object already has
    /// (CR 613.1e; Painter's Servant: "... are the chosen color in addition
    /// to their other colors").
    AddChosenColor,
    /// Layer 4: the creature type the source's "as enters, choose a creature
    /// type" chose (Lifecraft Engine).
    AddChosenCreatureType,
    /// "Gains embalm" on a graveyard card (CR 702.128a). Resolution fixes the
    /// embalm cost to that card's mana cost, recording a `GrantActivated`.
    GrantEmbalm,
    /// "Has no mana cost": the description of `CopyException::NoManaCost`,
    /// never a record of its own.
    #[author(runtime)]
    NoManaCost,
    /// Layer 6 abilities granted by a continuous effect.
    GrantActivated(Box<ActivatedAbilityDefinition>),
    GrantTriggered(Box<Ability>),
    GrantStatic(Box<StaticAbility>),
    /// "If a triggered ability of that creature triggers, that ability
    /// triggers an additional time" (CR 603.2d). A record on the creature,
    /// not an ability it has, so losing abilities doesn't remove it.
    TriggersAdditionalTime,
    /// Layer 7d, after setters, modifiers and counters.
    SwitchPt,
    /// Layer 4: adds creature subtypes ("becomes an Ally in addition to its
    /// other types").
    AddSubtypes(Vec<String>),
    /// Layer 4: loses every land type, basic or not (CR 305.7). It keeps its
    /// card types and its other subtypes.
    LoseLandTypes,
    /// Layer 4: becomes a creature in addition to its other types. A crewed
    /// Vehicle "becomes an artifact creature" (CR 702.122a) with its printed
    /// P/T, already an artifact; an earthbent land "becomes a 0/0 creature
    /// ... that's still a land", with its base P/T and haste as records of
    /// the same timestamp.
    BecomeCreature,
    /// Layer 4: loses the legendary supertype ("except it isn't
    /// legendary", CR 707.9b).
    Nonlegendary,
    /// Layer 4: gains the legendary supertype (CR 205.4); timestamp-ordered
    /// against `Nonlegendary`.
    Legendary,
    /// Layer 6: gains keywords.
    AddKeywords(Keywords),
    /// Layer 6: loses all abilities (CR 613.1f).
    LoseAllAbilities,
    /// Layer 6: retain mana abilities (Blood Sun).
    LoseNonManaAbilities,
    /// Layer 6: gains firebending N; grants add up.
    Firebending(u8),
    /// Layer 7b: sets base power and/or toughness; an absent value leaves
    /// that base alone.
    SetBasePt {
        power: Option<N>,
        toughness: Option<N>,
    },
    /// Layer 7c: gets +power/+toughness.
    ModifyPt {
        power: N,
        toughness: N,
    },
    /// A rules restriction on the affected permanent.
    Restriction(Restriction),
    /// A replacement provided by the affected object or player (CR 614).
    Replacement(Box<ReplacementEffect>),
    /// The Mount is saddled (CR 702.171b): a designation with no rules
    /// meaning of its own, read by "while saddled" abilities.
    Saddled,
    /// Layer 6: loses these keywords, whatever grants them.
    LoseKeywords(Keywords),
    /// Rules effect on a player: unspent mana of this color stays as steps
    /// and phases end (CR 106.4).
    KeepUnspentMana(Color),
    /// Rules effect on a player, applied in timestamp order (CR 613.11).
    MaxHandSize(MaxHandSize),
    /// Rules effect on the game, recorded on the player who created it:
    /// damage can't be prevented (CR 615.12). Prevention effects and
    /// protection's damage prevention don't apply while it lasts; other
    /// replacement effects on damage still do.
    DamageCantBePrevented(DamageKind),
    /// Rules effect on the game: spells and abilities can't be countered
    /// (CR 101.2, 701.6). They stay legal targets and the countering object's
    /// other effects still happen.
    NothingCanBeCountered,
    /// Rules effect on the game (CR 508.1d, 611.2c): each creature attacks
    /// each combat if able, and its controller's creatures attack a player
    /// other than the effect's controller if able. Applied to both players, it
    /// binds creatures that enter later; it does not goad.
    EachCreatureAttacksAndAvoidsController,
    /// One more land play for the affected player (CR 305.2).
    AdditionalLandPlay,
    /// CR 606.3 timing permission on the affected player.
    LoyaltyAtInstantSpeed(Box<super::predicate::CardPredicate>),
    /// The next creature card the player plays may be played as though it had
    /// flash (Scout's Warning). Playing a creature card ends every such record,
    /// even at ordinary timing.
    NextCreatureCastFlash,
    /// The next spell the player casts that matches the predicate may be cast
    /// without paying its mana cost (World War Hulk). Casting any matching
    /// spell ends every such record, whether or not the cost was waived.
    NextSpellFree(Box<super::predicate::CardPredicate>),
    /// The next spell the player casts that matches the predicate has storm
    /// (CR 702.40a; Storm, Force of Nature). The grant is latched onto the
    /// spell as it is cast, before it joins the turn's cast spells, and casting
    /// any matching spell ends every such record. Each record is a separate
    /// instance of storm (CR 702.40b).
    NextSpellHasStorm(Box<super::predicate::CardPredicate>),
    /// The next spell the player casts that the modifier's subject matches is
    /// priced by it (Don & Raph's affinity). Casting any matching spell ends
    /// every such record, even when the change reduced nothing.
    NextSpellCost(std::sync::Arc<super::cost_modification::CostModification>),
    /// Rules effect on a player: an exception to attack declaration or combat
    /// damage assignment for the creatures they control (CR 611.2c), read as
    /// a record so it survives ability loss and covers creatures entering
    /// later ("assign combat damage equal to toughness").
    CreatureRule(super::card::CreatureRule),
    /// Rules effect: a filtered block restriction on the affected creature
    /// (CR 509.1b). A record, not an ability, so losing all abilities leaves it.
    BlockRestriction(Box<super::card::BlockRestriction>),
    /// Rules effect on a player: spells they cast are priced by this
    /// modification while the record lasts (CR 601.2f).
    SpellCost(std::sync::Arc<super::cost_modification::CostModification>),
    /// Rules effect on a player: their life total can't change (CR 119.7):
    /// life gain, life loss and damage leave it alone, and they can pay no
    /// life other than 0 (CR 119.8).
    LifeTotalCantChange,
    /// Rules effect on a player: they can't activate power-up abilities
    /// (CR 702.193).
    CantActivatePowerUp,
    /// Rules effect on a player: they can't cast spells the predicate
    /// matches ("players can't cast spells this turn"). "Can't" beats any
    /// permission to cast (CR 101.2).
    CantCast(Box<crate::predicate::CardPredicate>),
    /// Rules effect on a player: they can't cast more than `each_turn` of the
    /// matching spells each turn (CR 601.3).
    CantCastMoreThan {
        spells: Box<crate::predicate::CardPredicate>,
        each_turn: u8,
    },
    /// The affected player has hexproof.
    Hexproof,
    /// Layer 2 (CR 613.1b): the source's controller (static ability) or
    /// the player specified at resolution controls the affected permanent.
    Control,
    /// "has all activated and triggered abilities of" the record's source
    /// definition (Koh, the Face Stealer's last chosen card), layer 6.
    HasAbilitiesOfSource,
    /// Layer 4: has all creature types (CR 205.3m), while it is a creature.
    /// A later type change that replaces its creature types or removes
    /// Creature ends it; losing abilities does not.
    AllCreatureTypes,
    /// The affected player can't gain life.
    CantGainLife,
    /// The affected player can cast spells only from their hand.
    CastOnlyFromHand,
    /// The affected player can cast spells only any time they could cast a
    /// sorcery (CR 307.5, 101.2): this beats flash and resolution-time casts.
    CastOnlyAsSorcery,
    /// The affected player can't cast spells or activate nonmana abilities.
    CantCastOrActivateNonmana,
    /// The affected player can't lose the game and their opponents can't win it.
    CantLoseAndOpponentsCantWin,
    /// "Damage that would reduce your life total to less than 1 reduces it to
    /// 1 instead" (CR 120.3a, 614.1a). Life loss that isn't damage ignores it.
    DamageLifeFloor,
    /// The first time the affected player flips a coin each turn, they win the flip.
    FirstCoinFlipWins,
    /// During their turn, the affected player may reuse an exhaust ability if
    /// they have begun none this turn.
    ReuseExhaustOnceEachTurn,
    /// The affected player may activate each power-up ability of their
    /// permanents one more time (CR 702.193). Each source stacks.
    ExtraPowerUpActivation,
    /// The affected player sees their opponents' hands (CR 402.3).
    SeesOpponentsHands,
    /// Each pip of this color in a cost the affected player pays may cost two life.
    PayLifeForMana(Color),
    /// The affected player may spend mana as though it were mana of any type
    /// to cast spells matching the predicate.
    SpendAnyManaToCast(Box<crate::predicate::CardPredicate>),
    /// The affected player can't draw cards (CR 101.2, 121.3).
    CantDraw,
}

impl<N> Modification<N> {
    /// For a cast prohibition (CR 601.3): the spells it names, and how many
    /// of them the player may still cast each turn. Zero is none.
    pub fn cast_prohibition(&self) -> Option<(&crate::predicate::CardPredicate, u8)> {
        match self {
            Self::CantCast(spells) => Some((spells, 0)),
            Self::CantCastMoreThan { spells, each_turn } => Some((spells, *each_turn)),
            _ => None,
        }
    }

    /// The first `Some` among this modification's amounts, in field order.
    pub fn find_amount<'a, T>(&'a self, mut f: impl FnMut(&'a N) -> Option<T>) -> Option<T> {
        match self {
            Self::SetBasePt { power, toughness } => {
                [power, toughness].into_iter().flatten().find_map(f)
            }
            Self::ModifyPt { power, toughness } => f(power).or_else(|| f(toughness)),
            Self::Copy(_)
            | Self::StateBasedActionDoesntApply(_)
            | Self::SetName(_)
            | Self::SetCreatureTypes(_)
            | Self::AddTypes(_)
            | Self::RemoveTypes(_)
            | Self::SetTypes { .. }
            | Self::SetColors(_)
            | Self::AddColors(_)
            | Self::GrantEmbalm
            | Self::TriggersAdditionalTime
            | Self::NoManaCost
            | Self::GrantActivated(_)
            | Self::GrantTriggered(_)
            | Self::GrantStatic(_)
            | Self::SwitchPt
            | Self::AddSubtypes(_)
            | Self::LoseLandTypes
            | Self::BecomeCreature
            | Self::Nonlegendary
            | Self::Legendary
            | Self::AddKeywords(_)
            | Self::LoseAllAbilities
            | Self::LoseNonManaAbilities
            | Self::Firebending(_)
            | Self::Restriction(_)
            | Self::Replacement(_)
            | Self::Saddled
            | Self::LoseKeywords(_)
            | Self::KeepUnspentMana(_)
            | Self::MaxHandSize(_)
            | Self::DamageCantBePrevented(_)
            | Self::NothingCanBeCountered
            | Self::EachCreatureAttacksAndAvoidsController
            | Self::AdditionalLandPlay
            | Self::LoyaltyAtInstantSpeed(_)
            | Self::NextCreatureCastFlash
            | Self::NextSpellFree(_)
            | Self::NextSpellHasStorm(_)
            | Self::NextSpellCost(_)
            | Self::CreatureRule(_)
            | Self::BlockRestriction(_)
            | Self::SpellCost(_)
            | Self::LifeTotalCantChange
            | Self::CantActivatePowerUp
            | Self::CantCast(_)
            | Self::CantCastMoreThan { .. }
            | Self::Hexproof
            | Self::Control
            | Self::HasAbilitiesOfSource
            | Self::AllCreatureTypes
            | Self::CantGainLife
            | Self::CantDraw
            | Self::CastOnlyFromHand
            | Self::CastOnlyAsSorcery
            | Self::CantCastOrActivateNonmana
            | Self::FirstCoinFlipWins
            | Self::ReuseExhaustOnceEachTurn
            | Self::ExtraPowerUpActivation
            | Self::SeesOpponentsHands
            | Self::PayLifeForMana(_)
            | Self::SpendAnyManaToCast(_)
            | Self::SetChosenColor
            | Self::AddChosenColor
            | Self::AddChosenCreatureType
            | Self::CantLoseAndOpponentsCantWin
            | Self::DamageLifeFloor => None,
        }
    }

    /// The flat observation name of the rule carried by this record.
    pub fn record_name(&self) -> &'static str {
        match self {
            Self::Restriction(kind) => kind.name(),
            Self::Replacement(effect) => effect.name(),
            _ => self.into_str(),
        }
    }

    pub fn replacement(effect: ReplacementEffect) -> Self {
        Self::Replacement(Box::new(effect))
    }

    /// A fixed power/toughness bonus (layer 7c).
    pub fn pump(power: i32, toughness: i32) -> Self
    where
        N: From<i32>,
    {
        Self::ModifyPt {
            power: power.into(),
            toughness: toughness.into(),
        }
    }

    /// Whether this modification can give a permanent the Creature card type.
    pub fn grants_creature_type(&self) -> bool {
        match self {
            Self::BecomeCreature => true,
            Self::AddTypes(types) | Self::SetTypes { types, .. } => {
                types.contains(&CardType::Creature)
            }
            _ => false,
        }
    }

    /// The record's form, with every amount resolved.
    pub fn resolve(&self, amount: impl FnMut(&N) -> i32) -> Modification<i32> {
        self.map_amount(amount)
    }

    pub fn map_amount<M>(&self, mut amount: impl FnMut(&N) -> M) -> Modification<M> {
        match self {
            Self::Copy(values) => Modification::Copy(values.clone()),
            Self::StateBasedActionDoesntApply(action) => {
                Modification::StateBasedActionDoesntApply(*action)
            }
            Self::SetName(name) => Modification::SetName(name.clone()),
            Self::SetCreatureTypes(types) => Modification::SetCreatureTypes(types.clone()),
            Self::AddTypes(types) => Modification::AddTypes(types.clone()),
            Self::RemoveTypes(types) => Modification::RemoveTypes(types.clone()),
            Self::SetTypes { types, subtypes } => Modification::SetTypes {
                types: types.clone(),
                subtypes: subtypes.clone(),
            },
            Self::SetColors(colors) => Modification::SetColors(colors.clone()),
            Self::AddColors(colors) => Modification::AddColors(colors.clone()),
            Self::SetChosenColor => Modification::SetChosenColor,
            Self::AddChosenColor => Modification::AddChosenColor,
            Self::AddChosenCreatureType => Modification::AddChosenCreatureType,
            Self::GrantEmbalm => Modification::GrantEmbalm,
            Self::TriggersAdditionalTime => Modification::TriggersAdditionalTime,
            Self::NoManaCost => Modification::NoManaCost,
            Self::GrantActivated(ability) => Modification::GrantActivated(ability.clone()),
            Self::GrantTriggered(ability) => Modification::GrantTriggered(ability.clone()),
            Self::GrantStatic(ability) => Modification::GrantStatic(ability.clone()),
            Self::SwitchPt => Modification::SwitchPt,
            Self::AddSubtypes(subtypes) => Modification::AddSubtypes(subtypes.clone()),
            Self::LoseLandTypes => Modification::LoseLandTypes,
            Self::BecomeCreature => Modification::BecomeCreature,
            Self::Nonlegendary => Modification::Nonlegendary,
            Self::Legendary => Modification::Legendary,
            Self::AddKeywords(keywords) => Modification::AddKeywords(*keywords),
            Self::LoseAllAbilities => Modification::LoseAllAbilities,
            Self::LoseNonManaAbilities => Modification::LoseNonManaAbilities,
            Self::Firebending(amount) => Modification::Firebending(*amount),
            Self::SetBasePt { power, toughness } => Modification::SetBasePt {
                power: power.as_ref().map(&mut amount),
                toughness: toughness.as_ref().map(&mut amount),
            },
            Self::ModifyPt { power, toughness } => Modification::ModifyPt {
                power: amount(power),
                toughness: amount(toughness),
            },
            Self::Restriction(kind) => Modification::Restriction(*kind),
            Self::Replacement(effect) => Modification::Replacement(effect.clone()),
            Self::Saddled => Modification::Saddled,
            Self::LoseKeywords(keywords) => Modification::LoseKeywords(*keywords),
            Self::KeepUnspentMana(color) => Modification::KeepUnspentMana(*color),
            Self::LoyaltyAtInstantSpeed(p) => Modification::LoyaltyAtInstantSpeed(p.clone()),
            Self::AdditionalLandPlay => Modification::AdditionalLandPlay,
            Self::MaxHandSize(change) => Modification::MaxHandSize(*change),
            Self::DamageCantBePrevented(kind) => Modification::DamageCantBePrevented(*kind),
            Self::NothingCanBeCountered => Modification::NothingCanBeCountered,
            Self::EachCreatureAttacksAndAvoidsController => {
                Modification::EachCreatureAttacksAndAvoidsController
            }
            Self::NextCreatureCastFlash => Modification::NextCreatureCastFlash,
            Self::NextSpellFree(p) => Modification::NextSpellFree(p.clone()),
            Self::NextSpellHasStorm(p) => Modification::NextSpellHasStorm(p.clone()),
            Self::NextSpellCost(modifier) => Modification::NextSpellCost(modifier.clone()),
            Self::CreatureRule(rule) => Modification::CreatureRule(*rule),
            Self::BlockRestriction(r) => Modification::BlockRestriction(r.clone()),
            Self::SpellCost(modifier) => Modification::SpellCost(modifier.clone()),
            Self::LifeTotalCantChange => Modification::LifeTotalCantChange,
            Self::CantActivatePowerUp => Modification::CantActivatePowerUp,
            Self::CantCast(spells) => Modification::CantCast(spells.clone()),
            Self::CantCastMoreThan { spells, each_turn } => Modification::CantCastMoreThan {
                spells: spells.clone(),
                each_turn: *each_turn,
            },
            Self::CantGainLife => Modification::CantGainLife,
            Self::CantDraw => Modification::CantDraw,
            Self::CastOnlyFromHand => Modification::CastOnlyFromHand,
            Self::CastOnlyAsSorcery => Modification::CastOnlyAsSorcery,
            Self::CantCastOrActivateNonmana => Modification::CantCastOrActivateNonmana,
            Self::CantLoseAndOpponentsCantWin => Modification::CantLoseAndOpponentsCantWin,
            Self::DamageLifeFloor => Modification::DamageLifeFloor,
            Self::FirstCoinFlipWins => Modification::FirstCoinFlipWins,
            Self::ReuseExhaustOnceEachTurn => Modification::ReuseExhaustOnceEachTurn,
            Self::ExtraPowerUpActivation => Modification::ExtraPowerUpActivation,
            Self::SeesOpponentsHands => Modification::SeesOpponentsHands,
            Self::PayLifeForMana(color) => Modification::PayLifeForMana(*color),
            Self::SpendAnyManaToCast(spells) => Modification::SpendAnyManaToCast(spells.clone()),
            Self::Hexproof => Modification::Hexproof,
            Self::Control => Modification::Control,
            Self::HasAbilitiesOfSource => Modification::HasAbilitiesOfSource,
            Self::AllCreatureTypes => Modification::AllCreatureTypes,
        }
    }
}

/// Exceptions applied to copiable characteristics (CR 707.9b). Keep the
/// serialized vocabulary shared with continuous modifications for saved policies.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[serde(rename = "Modification")]
pub enum CopyException<N = i32> {
    AddSubtypes(Vec<String>),
    SetCreatureTypes(Vec<String>),
    AddTypes(Vec<CardType>),
    SetTypes {
        types: Vec<CardType>,
        subtypes: Vec<String>,
    },
    SetColors(Colors),
    BecomeCreature,
    GrantActivated(Box<ActivatedAbilityDefinition>),
    GrantTriggered(Box<Ability>),
    GrantStatic(Box<StaticAbility>),
    /// "Except it has [ability] if that creature doesn't have [ability]"
    /// (Flesh Duplicate): granted only when the copiable values have no
    /// static of the same kind, whatever its amount.
    GrantStaticIfAbsent(Box<StaticAbility>),
    Nonlegendary,
    /// "Except it has no mana cost" (CR 707.9b, 702.128a).
    NoManaCost,
    /// "Except its name is X" (CR 707.9b): part of the copiable values, so a
    /// copy of the copy keeps it.
    SetName(String),
    /// "Except it's legendary" (CR 707.9b).
    Legendary,
    AddKeywords(Keywords),
    SetBasePt {
        power: Option<N>,
        toughness: Option<N>,
    },
}

impl<N> CopyException<N> {
    /// The first `Some` among this exception's amounts, in field order.
    pub fn find_amount<'a, T>(&'a self, f: impl FnMut(&'a N) -> Option<T>) -> Option<T> {
        match self {
            Self::SetBasePt { power, toughness } => {
                [power, toughness].into_iter().flatten().find_map(f)
            }
            Self::AddSubtypes(_)
            | Self::SetCreatureTypes(_)
            | Self::AddTypes(_)
            | Self::SetTypes { .. }
            | Self::SetColors(_)
            | Self::BecomeCreature
            | Self::GrantActivated(_)
            | Self::GrantTriggered(_)
            | Self::GrantStatic(_)
            | Self::GrantStaticIfAbsent(_)
            | Self::Nonlegendary
            | Self::NoManaCost
            | Self::SetName(_)
            | Self::Legendary
            | Self::AddKeywords(_) => None,
        }
    }

    /// The same exception with each amount replaced by `amount` of it: read
    /// at resolution into a number, or a resolved number back into a value
    /// for description.
    pub fn map<M>(&self, mut amount: impl FnMut(&N) -> M) -> CopyException<M> {
        match self {
            Self::SetBasePt { power, toughness } => CopyException::SetBasePt {
                power: power.as_ref().map(&mut amount),
                toughness: toughness.as_ref().map(amount),
            },
            Self::AddSubtypes(types) => CopyException::AddSubtypes(types.clone()),
            Self::SetCreatureTypes(types) => CopyException::SetCreatureTypes(types.clone()),
            Self::AddTypes(types) => CopyException::AddTypes(types.clone()),
            Self::SetTypes { types, subtypes } => CopyException::SetTypes {
                types: types.clone(),
                subtypes: subtypes.clone(),
            },
            Self::SetColors(colors) => CopyException::SetColors(colors.clone()),
            Self::BecomeCreature => CopyException::BecomeCreature,
            Self::GrantActivated(ability) => CopyException::GrantActivated(ability.clone()),
            Self::GrantTriggered(ability) => CopyException::GrantTriggered(ability.clone()),
            Self::GrantStatic(ability) => CopyException::GrantStatic(ability.clone()),
            Self::GrantStaticIfAbsent(ability) => {
                CopyException::GrantStaticIfAbsent(ability.clone())
            }
            Self::Nonlegendary => CopyException::Nonlegendary,
            Self::NoManaCost => CopyException::NoManaCost,
            Self::SetName(name) => CopyException::SetName(name.clone()),
            Self::Legendary => CopyException::Legendary,
            Self::AddKeywords(keywords) => CopyException::AddKeywords(*keywords),
        }
    }
}

impl<N: Clone> CopyException<N> {
    /// Common representation for text and policy projection.
    pub fn modification(&self) -> Modification<N> {
        match self {
            Self::SetBasePt { power, toughness } => Modification::SetBasePt {
                power: power.clone(),
                toughness: toughness.clone(),
            },
            Self::AddSubtypes(types) => Modification::AddSubtypes(types.clone()),
            Self::SetCreatureTypes(types) => Modification::SetCreatureTypes(types.clone()),
            Self::AddTypes(types) => Modification::AddTypes(types.clone()),
            Self::SetTypes { types, subtypes } => Modification::SetTypes {
                types: types.clone(),
                subtypes: subtypes.clone(),
            },
            Self::SetColors(colors) => Modification::SetColors(colors.clone()),
            Self::BecomeCreature => Modification::BecomeCreature,
            Self::GrantActivated(ability) => Modification::GrantActivated(ability.clone()),
            Self::GrantTriggered(ability) => Modification::GrantTriggered(ability.clone()),
            Self::GrantStatic(ability) | Self::GrantStaticIfAbsent(ability) => {
                Modification::GrantStatic(ability.clone())
            }
            Self::Nonlegendary => Modification::Nonlegendary,
            Self::NoManaCost => Modification::NoManaCost,
            Self::SetName(name) => Modification::SetName(name.clone()),
            Self::Legendary => Modification::Legendary,
            Self::AddKeywords(keywords) => Modification::AddKeywords(*keywords),
        }
    }
}

impl CopyException {
    pub fn apply(&self, definition: &mut PrintedCharacteristics) {
        match self {
            Self::AddSubtypes(subtypes) => {
                for subtype in subtypes {
                    // CR 205.3d: the copied card types, not the original
                    // permanent's animation or other layer effects, matter.
                    if definition
                        .types
                        .types
                        .iter()
                        .any(|&kind| crate::subtype::subtype_corresponds_to(subtype, kind))
                        && !definition.subtypes.contains(subtype)
                    {
                        definition.subtypes.push(subtype.clone());
                    }
                }
            }
            Self::SetCreatureTypes(types) => {
                definition
                    .subtypes
                    .retain(|subtype| !crate::subtype::is_creature_type(subtype));
                definition.subtypes.extend(types.iter().cloned());
                definition.keywords = definition
                    .keywords
                    .without(Keywords::of(&[crate::card::Keyword::Changeling]));
                omit_copy_cda(definition, |modification| match modification {
                    Modification::AllCreatureTypes | Modification::SetCreatureTypes(_) => true,
                    Modification::AddSubtypes(types)
                    | Modification::SetTypes {
                        subtypes: types, ..
                    } => types
                        .iter()
                        .any(|subtype| crate::subtype::is_creature_type(subtype)),
                    _ => false,
                });
            }
            Self::BecomeCreature => {
                definition.types.types.insert(CardType::Creature);
            }
            Self::AddTypes(types) => definition.types.types.extend(types),
            Self::SetTypes { types, subtypes } => {
                use crate::subtype::{is_creature_type, subtype_category, subtype_corresponds_to};

                // CR 205.1a and 205.3d: keep spell types and subtypes of
                // surviving types whose subtype category wasn't set.
                let mut new_types = std::mem::take(&mut definition.types);
                new_types
                    .types
                    .retain(|kind| matches!(kind, CardType::Instant | CardType::Sorcery));
                new_types.types.extend(types);
                let keeps_subtype = |subtype: &str| {
                    new_types
                        .types
                        .iter()
                        .any(|&kind| subtype_corresponds_to(subtype, kind))
                        && !subtypes
                            .iter()
                            .any(|set| subtype_category(set) == subtype_category(subtype))
                };
                definition.subtypes.retain(|subtype| keeps_subtype(subtype));
                definition.subtypes.extend(subtypes.iter().cloned());
                let keeps_creature_types = new_types.has_creature_subtypes()
                    && !subtypes.iter().any(|subtype| is_creature_type(subtype));
                if !keeps_creature_types {
                    definition.keywords = definition
                        .keywords
                        .without(Keywords::of(&[crate::card::Keyword::Changeling]));
                }
                omit_copy_cda(definition, |modification| match modification {
                    Modification::AddTypes(_)
                    | Modification::SetTypes { .. }
                    | Modification::BecomeCreature => true,
                    Modification::AllCreatureTypes | Modification::SetCreatureTypes(_) => {
                        !keeps_creature_types
                    }
                    Modification::AddSubtypes(types) => {
                        types.iter().any(|subtype| !keeps_subtype(subtype))
                    }
                    _ => false,
                });
                definition.types = new_types;
            }
            Self::SetColors(colors) => {
                definition.color_override = Some(colors.clone());
                omit_copy_cda(definition, |modification| {
                    matches!(
                        modification,
                        Modification::SetColors(_) | Modification::AddColors(_)
                    )
                });
            }
            // "Except it has [this card's] other abilities" (CR 707.9b).
            Self::GrantActivated(ability) => {
                definition.activated_abilities.push((**ability).clone())
            }
            Self::GrantTriggered(ability) => definition.abilities.push((**ability).clone()),
            Self::GrantStatic(ability) => definition.add_static((**ability).clone()),
            Self::GrantStaticIfAbsent(ability) => {
                let kind = std::mem::discriminant(&**ability);
                if !definition
                    .statics
                    .iter()
                    .any(|present| std::mem::discriminant(present) == kind)
                {
                    definition.add_static((**ability).clone());
                }
            }
            Self::Nonlegendary => definition
                .supertypes
                .retain(|supertype| !supertype.eq_ignore_ascii_case("legendary")),
            Self::NoManaCost => definition.mana_cost = None,
            Self::SetName(name) => definition.name = name.clone(),
            Self::Legendary => {
                if !definition
                    .supertypes
                    .iter()
                    .any(|supertype| supertype.eq_ignore_ascii_case("legendary"))
                {
                    definition.supertypes.push("Legendary".into());
                }
            }
            Self::AddKeywords(keywords) => {
                definition.keywords = definition.keywords.union(*keywords);
            }
            Self::SetBasePt { power, toughness } => {
                // CR 707.9d: a copy with fixed P/T omits any CDA that defines
                // either characteristic being replaced.
                omit_copy_cda(definition, |modification| {
                    matches!(modification, Modification::SetBasePt {
                        power: defined_power, toughness: defined_toughness,
                    } if (power.is_some() && defined_power.is_some())
                        || (toughness.is_some() && defined_toughness.is_some()))
                });
                definition.power = power.or(definition.power);
                definition.toughness = toughness.or(definition.toughness);
            }
        }
    }
}

/// CR 707.9d: an exception that defines a characteristic omits its CDA.
fn omit_copy_cda(
    definition: &mut PrintedCharacteristics,
    defines_characteristic: impl Fn(&Modification<EffectValue>) -> bool,
) {
    definition.statics.retain(|ability| {
        !matches!(ability, StaticAbility::Continuous(effect)
            if effect.characteristic_defining && effect.modifications.iter().any(&defines_characteristic))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::Keyword;

    /// CR 707.9b: a name and supertype exception edits the copiable values,
    /// which a later copy of the copy reads.
    #[test]
    fn name_and_legendary_exceptions_rewrite_the_copiable_values() {
        let mut values = PrintedCharacteristics {
            name: "Glider Staff".into(),
            ..Default::default()
        };
        CopyException::SetName("Absorbing Man".into()).apply(&mut values);
        CopyException::Legendary.apply(&mut values);
        CopyException::Legendary.apply(&mut values);
        assert_eq!(values.name, "Absorbing Man");
        assert_eq!(values.supertypes, ["Legendary"]);
    }

    #[test]
    fn modification_restriction_replacement_and_static_variants_are_disjoint() {
        use strum::VariantNames;

        use crate::card::StaticScope;

        // Both containers wrap the same rule type under the same name.
        let rule = Restriction::CantBlock;
        let temporary: Modification = Modification::Restriction(rule);
        let printed = StaticAbility::restriction(StaticScope::This, rule);
        assert!(matches!(temporary, Modification::Restriction(kind) if kind == rule));
        assert!(matches!(printed, StaticAbility::Restriction(ability) if ability.kind == rule));

        let enums = [
            ("Modification", Modification::<i32>::VARIANTS),
            ("StaticAbility", StaticAbility::VARIANTS),
            ("Restriction", Restriction::VARIANTS),
            ("ReplacementEffect", ReplacementEffect::VARIANTS),
        ];
        for (i, &(left, names)) in enums.iter().enumerate() {
            for &(right, other_names) in &enums[i + 1..] {
                for name in names {
                    // These containers express the same rules, including
                    // additional triggers scoped by a static ability or
                    // recorded on a creature by a continuous effect.
                    if left == "Modification"
                        && right == "StaticAbility"
                        && matches!(
                            *name,
                            "Restriction"
                                | "CreatureRule"
                                | "BlockRestriction"
                                | "TriggersAdditionalTime"
                        )
                    {
                        continue;
                    }
                    assert!(
                        !other_names.contains(name),
                        "{left} and {right} share {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn copy_exceptions_omit_cdas_for_replaced_color_and_creature_types() {
        let pt = StaticAbility::cda(vec![Modification::SetBasePt {
            power: Some(EffectValue::Fixed(2)),
            toughness: Some(EffectValue::Fixed(2)),
        }]);
        let mut printing = PrintedCharacteristics {
            subtypes: vec!["Clue".into(), "Bird".into()],
            keywords: Keywords::of(&[Keyword::Changeling, Keyword::Flying]),
            statics: vec![
                StaticAbility::cda(vec![Modification::SetColors([Color::Blue].into())]),
                StaticAbility::cda(vec![Modification::AllCreatureTypes]),
                pt.clone(),
            ],
            ..Default::default()
        };
        CopyException::SetCreatureTypes(vec!["Frog".into()]).apply(&mut printing);
        CopyException::SetColors([Color::Green].into()).apply(&mut printing);
        assert_eq!(printing.subtypes, ["Clue", "Frog"]);
        assert_eq!(printing.colors(), [Color::Green].into());
        assert_eq!(printing.keywords, Keywords::of(&[Keyword::Flying]));
        assert_eq!(printing.statics, [pt]);
    }

    #[test]
    fn a_copy_type_replacement_drops_inapplicable_subtypes_and_type_cdas() {
        use crate::card::CardTypes;

        let mut printing = PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Equipment".into(), "Dog".into()],
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Changeling, Keyword::Flying]),
            statics: vec![StaticAbility::cda(vec![Modification::AllCreatureTypes])],
            ..Default::default()
        };
        CopyException::SetTypes {
            types: vec![CardType::Creature],
            subtypes: vec!["Demon".into()],
        }
        .apply(&mut printing);
        assert_eq!(printing.types, CardTypes::new([CardType::Creature]));
        assert_eq!(printing.subtypes, ["Demon"]);
        assert_eq!(printing.supertypes, ["Legendary"]);
        assert_eq!(printing.keywords, Keywords::of(&[Keyword::Flying]));
        assert!(printing.statics.is_empty());
    }
}

/// A copy effect (CR 707.2) on the object it makes a copy: what it copies
/// and the exceptions that are part of its copiable values. `Object`'s
/// definition is the result; this keeps the inputs for observation.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct CopyEffect {
    /// The printed definition at the root of the copy chain.
    pub of: CardDefId,
    /// Exceptions in the order they applied, a copied copy's first: a copy
    /// of a copy inherits them (CR 707.9b).
    pub exceptions: Vec<CopyException>,
    /// CR 607.5: the linked set each retained ability keeps, by the index in
    /// `exceptions` of the `GrantActivated` that gives it.
    #[serde(skip)]
    pub linked_sets: Vec<(usize, crate::ability::AbilitySet)>,
}

impl CopyEffect {
    /// The retained links by ability slot, for a face this copy shows with
    /// `activated_len` activated abilities. Each shown face has every
    /// `GrantActivated` exception appended, in order, after its own.
    pub fn retained_links(
        &self,
        activated_len: usize,
    ) -> impl Iterator<Item = (usize, crate::ability::AbilitySet)> + '_ {
        self.linked_sets.iter().map(move |&(index, set)| {
            let following = self.exceptions[index..]
                .iter()
                .filter(|exception| matches!(exception, CopyException::GrantActivated(_)))
                .count();
            (activated_len - following, set)
        })
    }
}

/// How long a continuous effect lasts.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum EffectDuration {
    /// Ends in the cleanup step (CR 514.2).
    EndOfTurn,
    /// No stated duration: for the rest of the game, or for as long as an
    /// affected object remains the same object (CR 400.7).
    Indefinite,
    /// "For as long as you control [this]": ends once the effect's
    /// controller no longer controls its exact source object (CR 611.2b).
    WhileYouControlSource,
    /// "Until your next turn": ends as the record controller's next turn
    /// begins, before that turn's untap step phases anything in (CR 502.1).
    UntilYourNextTurn,
    /// "Until the end of your next turn": becomes `EndOfTurn` as the record
    /// controller's next turn begins, then ends in that turn's cleanup step.
    UntilEndOfYourNextTurn,
    /// Ends when the exact exiled source is cast (CR 611.2).
    UntilSourceCastFromExile,
    /// "It doesn't untap during its controller's next untap step": ends
    /// after the untap step of the affected permanent's controller at that
    /// time, whether or not it would have untapped.
    ControllersNextUntapStep,
    /// "Won't untap during your next untap step" (exert, CR 701.43a): binds
    /// only on the record controller's untap step and ends after it, whoever
    /// controls the affected permanent by then.
    YourNextUntapStep,
    /// "For as long as [this] remains on the battlefield": ends once its
    /// exact source object leaves the battlefield, whoever controls it
    /// (CR 611.2b).
    WhileSourceOnBattlefield,
    /// "For as long as [this] remains tapped": never starts if its exact
    /// source isn't tapped, and ends once it untaps, leaves the battlefield
    /// or phases out, whoever controls it (CR 611.2b).
    WhileSourceTapped,
    /// "For as long as [that permanent] has a [kind] counter on it": ends
    /// for good once the affected object has none, even if it gets another
    /// later (CR 611.2b).
    WhileAffectedHasCounter(crate::permanent::CounterKind),
    /// "Until end of combat": ends as the end of combat step ends, or in the
    /// cleanup step if combat never ended (CR 511.3, 514.2).
    EndOfCombat,
    /// "Until you lose control of [it]" (CR 702.62a): ends once someone other
    /// than the record controller controls the affected permanent.
    WhileYouControlAffected,
}

impl EffectDuration {
    /// Whether the effect lasts only while its exact source stays as it was.
    pub fn reads_source(self, read: super::ability::ContextRead) -> bool {
        match self {
            Self::WhileYouControlSource
            | Self::WhileSourceOnBattlefield
            | Self::WhileSourceTapped
            | Self::UntilSourceCastFromExile => read == super::ability::ContextRead::SourceObject,
            Self::WhileYouControlAffected
            | Self::EndOfTurn
            | Self::EndOfCombat
            | Self::Indefinite
            | Self::UntilYourNextTurn
            | Self::UntilEndOfYourNextTurn
            | Self::ControllersNextUntapStep
            | Self::YourNextUntapStep
            | Self::WhileAffectedHasCounter(_) => false,
        }
    }
}

/// Whom a continuous effect record affects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub enum Affected {
    Player(PlayerId),
    /// Waiting to bind to the next spell this player actually casts (CR 601.2i).
    NextSpell(PlayerId),
    /// One stack or battlefield incarnation; the record ends when it changes zones
    /// (CR 400.7). An effect affecting a set fixed at resolution (CR 611.2c)
    /// is one record per object, sharing a timestamp.
    Object(#[serde(serialize_with = "crate::game_object::exact")] ObjectId),
}

/// One continuous effect from a resolved spell or ability.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct ContinuousEffect {
    /// From the game's object-id clock, shared with permanents' timestamps
    /// (CR 613.7).
    pub timestamp: Timestamp,
    /// The definition of the spell or ability's source, kept after the
    /// source leaves (last-known information).
    pub source: Option<CardDefId>,
    pub controller: PlayerId,
    pub affected: Affected,
    pub modification: Modification,
    pub duration: EffectDuration,
    /// The exact source object for a source-bound duration or for a player
    /// replacement, protection, or granted static.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::game_object::exact")]
    pub source_object: Option<ObjectId>,
}

impl ContinuousEffect {
    pub fn affects_object(&self, object: ObjectId) -> bool {
        self.affected == Affected::Object(object)
    }

    pub fn affects_player(&self, player: PlayerId) -> bool {
        self.affected == Affected::Player(player)
    }
}

/// Categories of player records consulted while pricing or spending a spell.
#[derive(Clone, Copy)]
pub enum SpellCostRecord {
    Increase = 1,
    GenericReduction = 2,
    ManaReduction = 4,
    OneShot = 8,
}

impl SpellCostRecord {
    fn bits(modification: &Modification) -> u8 {
        let (modifier, one_shot) = match modification {
            Modification::SpellCost(modifier) => (modifier, 0),
            Modification::NextSpellCost(modifier) => (modifier, Self::OneShot as u8),
            _ => return 0,
        };
        let price = match modifier.change {
            CostChange::Increase(_) => Self::Increase as u8,
            CostChange::Reduce {
                amount: ManaAmount::Generic(_),
                ..
            } => Self::GenericReduction as u8,
            CostChange::Reduce {
                amount: ManaAmount::Mana(_),
                ..
            } => Self::ManaReduction as u8,
            CostChange::Alternative(_) | CostChange::Loyalty(_) => 0,
        };
        price | one_shot
    }
}

/// Every continuous-effect record in timestamp order, indexed by whom it
/// affects so a permanent's layers read only its own records. The canonical
/// state hash serializes the ordered records alone (`as_slice`); the index
/// is derived and rebuilt when records end.
#[derive(Clone, Debug, Default)]
pub struct EffectRecords {
    /// Absent when there are no records, so empty effects cost no allocation
    /// and forks share the populated table until one of them writes.
    inner: Option<Arc<EffectRecordsInner>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct EffectRecordsInner {
    records: Vec<ContinuousEffect>,
    /// Indices into `records` by affected object, ascending.
    by_object: BTreeMap<ObjectId, Vec<usize>>,
    /// Indices into `records` by affected player, ascending.
    by_player: [Vec<usize>; 2],
    next_spell: [Vec<usize>; 2],
    /// Common battlefield reads skip the object index when these records are absent.
    restriction_bits: u32,
    /// Four SpellCostRecord bits per player.
    spell_cost_bits: u8,
    has_copy: bool,
    has_card_ability: bool,
    has_replacement: bool,
    /// A prevention shield watches one exact damage source (CR 615.12).
    has_exact_damage_source: bool,
}

impl PartialEq for EffectRecords {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }
}

impl Eq for EffectRecords {}

impl EffectRecordsInner {
    fn push(&mut self, record: ContinuousEffect) {
        let index = self.records.len();
        match record.affected {
            Affected::Object(object) => self.by_object.entry(object).or_default().push(index),
            Affected::Player(player) => {
                self.by_player[player.0].push(index);
                self.spell_cost_bits |=
                    SpellCostRecord::bits(&record.modification) << (4 * player.0);
            }
            Affected::NextSpell(player) => self.next_spell[player.0].push(index),
        }
        match record.modification {
            Modification::Copy(_) => self.has_copy = true,
            Modification::GrantActivated(ref ability)
                if ability.zone != ActivationZone::Battlefield =>
            {
                self.has_card_ability = true;
            }
            Modification::Restriction(kind) => self.restriction_bits |= kind.bit(),
            Modification::Replacement(ref effect) => {
                self.has_replacement = true;
                if matches!(
                    &**effect,
                    ReplacementEffect::ModifyDamage {
                        source: DamageSource::Exact(_),
                        ..
                    }
                ) {
                    self.has_exact_damage_source = true;
                }
            }
            _ => {}
        }
        self.records.push(record);
    }
}

impl EffectRecords {
    fn write(&mut self) -> &mut EffectRecordsInner {
        Arc::make_mut(self.inner.get_or_insert_with(Default::default))
    }

    pub fn push(&mut self, record: ContinuousEffect) {
        self.write().push(record);
    }

    pub fn extend(&mut self, records: impl IntoIterator<Item = ContinuousEffect>) {
        let mut records = records.into_iter();
        let Some(first) = records.next() else {
            return;
        };
        let inner = self.write();
        inner.push(first);
        for record in records {
            inner.push(record);
        }
    }

    /// Bind the player's waiting effects to the stack appearance just cast.
    /// Keep the original timestamps and record order when changing their subject.
    pub fn bind_next_spell(&mut self, player: PlayerId, spell: ObjectId) {
        if !self.awaits_spell(player) {
            return;
        }
        let inner = self.write();
        let waiting = std::mem::take(&mut inner.next_spell[player.0]);
        for &index in &waiting {
            let effect = &mut inner.records[index];
            effect.affected = Affected::Object(spell);
            effect.duration = EffectDuration::Indefinite;
        }
        inner.by_object.entry(spell).or_default().extend(waiting);
    }

    pub fn awaits_spell(&self, player: PlayerId) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|inner| !inner.next_spell[player.0].is_empty())
    }

    /// Records affecting `object`, in timestamp order.
    #[inline]
    pub fn on(&self, object: ObjectId) -> impl DoubleEndedIterator<Item = &ContinuousEffect> {
        self.inner.as_deref().into_iter().flat_map(move |inner| {
            inner
                .by_object
                .get(&object)
                .into_iter()
                .flat_map(|indices| indices.iter().map(|&index| &inner.records[index]))
        })
    }

    /// The latest layer-1 copy on this appearance (CR 613.2a, 613.7).
    #[inline]
    pub fn copy_on(&self, object: ObjectId) -> Option<(&CopiableValues, Timestamp)> {
        if !self.inner.as_ref().is_some_and(|inner| inner.has_copy) {
            return None;
        }
        self.on(object)
            .rev()
            .find_map(|record| match &record.modification {
                Modification::Copy(values) => Some((values.as_ref(), record.timestamp)),
                _ => None,
            })
    }

    /// Activated abilities granted to this card that function outside the
    /// battlefield, in timestamp order.
    #[inline]
    pub fn card_abilities_on(
        &self,
        object: ObjectId,
    ) -> impl Iterator<Item = &ActivatedAbilityDefinition> {
        self.inner
            .as_deref()
            .filter(|inner| inner.has_card_ability)
            .and_then(|inner| Some((inner, inner.by_object.get(&object)?)))
            .into_iter()
            .flat_map(|(inner, indices)| indices.iter().map(|&index| &inner.records[index]))
            .filter_map(|record| match &record.modification {
                Modification::GrantActivated(ability)
                    if ability.zone != ActivationZone::Battlefield =>
                {
                    Some(ability.as_ref())
                }
                _ => None,
            })
    }

    /// Records affecting `player`, in timestamp order.
    #[inline]
    pub fn on_player(&self, player: PlayerId) -> impl Iterator<Item = &ContinuousEffect> {
        self.inner.as_deref().into_iter().flat_map(move |inner| {
            inner.by_player[player.0]
                .iter()
                .map(|&index| &inner.records[index])
        })
    }

    /// Whether `player`'s turn start would end any of their "until the end of
    /// your next turn" records.
    pub fn has_end_of_your_next_turn(&self, player: PlayerId) -> bool {
        self.iter().any(|effect| {
            effect.duration == EffectDuration::UntilEndOfYourNextTurn && effect.controller == player
        })
    }

    /// `player`'s turn begins: their "until the end of your next turn" records
    /// now end in this turn's cleanup step.
    pub fn begin_end_of_your_next_turn(&mut self, player: PlayerId) {
        if !self.has_end_of_your_next_turn(player) {
            return;
        }
        for effect in &mut self.write().records {
            if effect.duration == EffectDuration::UntilEndOfYourNextTurn
                && effect.controller == player
            {
                effect.duration = EffectDuration::EndOfTurn;
            }
        }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, ContinuousEffect> {
        self.as_slice().iter()
    }

    pub fn as_slice(&self) -> &[ContinuousEffect] {
        self.inner.as_deref().map_or(&[], |inner| &inner.records)
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_none()
    }

    pub fn has_spell_cost(&self, player: PlayerId, kind: SpellCostRecord) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|inner| inner.spell_cost_bits & ((kind as u8) << (4 * player.0)) != 0)
    }

    pub fn has_spell_costs(&self, player: PlayerId) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|inner| (inner.spell_cost_bits >> (4 * player.0)) & 0b1111 != 0)
    }

    /// Whether any record carries this kind of restriction.
    #[inline]
    pub fn has_restriction(&self, kind: Restriction) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|inner| inner.restriction_bits & kind.bit() != 0)
    }

    /// Whether any record carries a replacement or prevention effect.
    #[inline]
    pub fn has_replacement(&self) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|inner| inner.has_replacement)
    }

    /// Keep the records `keep` accepts, in order, and rebuild the index.
    /// Leaves a shared table untouched when every record is kept.
    /// CR 400.7a: a prevention effect watching a permanent spell as a source
    /// of damage keeps watching the permanent it becomes.
    pub fn retarget_damage_source(&mut self, spell: ObjectId, permanent: ObjectId) {
        if !self
            .inner
            .as_ref()
            .is_some_and(|inner| inner.has_exact_damage_source)
        {
            return;
        }
        let watched = DamageSource::Exact(spell);
        let watches = |record: &ContinuousEffect| {
            matches!(&record.modification, Modification::Replacement(effect)
                if matches!(&**effect, ReplacementEffect::ModifyDamage { source, .. }
                    if *source == watched))
        };
        if !self.iter().any(watches) {
            return;
        }
        for record in &mut self.write().records {
            if let Modification::Replacement(effect) = &mut record.modification {
                if let ReplacementEffect::ModifyDamage { source, .. } = &mut **effect {
                    if *source == watched {
                        *source = DamageSource::Exact(permanent);
                    }
                }
            }
        }
    }

    pub fn retain(&mut self, mut keep: impl FnMut(&ContinuousEffect) -> bool) {
        let Some(shared) = self.inner.as_ref() else {
            return;
        };
        let Some(first_drop) = shared.records.iter().position(|record| !keep(record)) else {
            return;
        };
        let mut rebuilt = EffectRecordsInner::default();
        for record in &shared.records[..first_drop] {
            rebuilt.push(record.clone());
        }
        for record in &shared.records[first_drop + 1..] {
            if keep(record) {
                rebuilt.push(record.clone());
            }
        }
        if rebuilt.records.is_empty() {
            self.inner = None;
            return;
        }
        self.inner = Some(Arc::new(rebuilt));
    }
}

#[cfg(test)]
mod effect_records_tests {
    use super::*;

    fn record(affected: Affected, duration: EffectDuration) -> ContinuousEffect {
        ContinuousEffect {
            timestamp: Timestamp(0),
            source: None,
            controller: PlayerId(0),
            affected,
            modification: Modification::AllCreatureTypes,
            duration,
            source_object: None,
        }
    }

    #[test]
    fn fork_writes_do_not_reach_the_source() {
        let mut source = EffectRecords::default();
        source.push(record(
            Affected::Object(ObjectId::in_slot(1, 0)),
            EffectDuration::EndOfTurn,
        ));
        let mut fork = source.clone();
        fork.push(record(
            Affected::Object(ObjectId::in_slot(2, 0)),
            EffectDuration::EndOfTurn,
        ));
        assert_eq!(source.as_slice().len(), 1);
        assert_eq!(fork.as_slice().len(), 2);
        assert_eq!(source.on(ObjectId::in_slot(2, 0)).count(), 0);
    }

    #[test]
    fn retaining_everything_keeps_the_shared_table() {
        let mut source = EffectRecords::default();
        source.push(record(
            Affected::Object(ObjectId::in_slot(1, 0)),
            EffectDuration::EndOfTurn,
        ));
        let mut fork = source.clone();
        fork.retain(|_| true);
        assert!(Arc::ptr_eq(
            source.inner.as_ref().unwrap(),
            fork.inner.as_ref().unwrap()
        ));
    }

    #[test]
    fn retaining_nothing_equals_default() {
        let mut records = EffectRecords::default();
        records.push(record(
            Affected::Object(ObjectId::in_slot(1, 0)),
            EffectDuration::EndOfTurn,
        ));
        records.retain(|_| false);
        assert_eq!(records, EffectRecords::default());
        assert!(records.is_empty());
    }

    #[test]
    fn turn_start_without_matching_records_keeps_the_shared_table() {
        let mut source = EffectRecords::default();
        source.push(record(
            Affected::Object(ObjectId::in_slot(1, 0)),
            EffectDuration::EndOfTurn,
        ));
        let mut fork = source.clone();
        fork.begin_end_of_your_next_turn(PlayerId(0));
        assert!(Arc::ptr_eq(
            source.inner.as_ref().unwrap(),
            fork.inner.as_ref().unwrap()
        ));
    }
}
