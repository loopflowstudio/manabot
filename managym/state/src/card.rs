use crate::ability::{Modes, ObjectClause, Program};
use crate::cost_modification::{ActivatedKind, CostModification};
use crate::payment::Toward;
use std::{borrow::Cow, collections::BTreeSet, fmt, sync::Arc};
use strum::VariantArray;

use super::{
    ability::{
        effect_target_clauses, effect_target_requirements, Ability, Actor, Condition, Effect,
        EffectValue, ObjectSelector, PaymentCost, PlayerSelector, TargetClauses, TargetRequirement,
        TargetSpec, Whose,
    },
    game_object::{ObjectId, PlayerId},
    mana::{Color, Colors, Mana, ManaCost},
    payment::How,
    permanent::CounterKind,
    permission::{PlayCost, PlayFace, PlayKeyword, PlayScope, PlayTerms, StaticPlay},
    predicate::CardPredicate,
    zone::ZoneType,
};

/// Stable index of an immutable card definition in a `ContentPack`.
///
/// The numeric value deliberately matches the legacy `registry_key` exposed
/// through observations so the Python and fixed-action ABIs do not change.
#[repr(transparent)]
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
pub struct CardDefId(pub u32);

impl CardDefId {
    /// Absent definition join in the runtime object's fixed-width identity slot.
    pub const ANONYMOUS: Self = Self(u32::MAX);

    pub fn catalog_id(self) -> Option<Self> {
        (self != Self::ANONYMOUS).then_some(self)
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    crate::walk::Walk,
    VariantArray,
)]
pub enum CardType {
    Creature,
    Instant,
    Sorcery,
    Planeswalker,
    Land,
    Enchantment,
    Artifact,
    Kindred,
    Battle,
}

impl CardType {
    /// Permanent types (CR 205.2a), in alphabetical order.
    pub const PERMANENT_TYPES: [CardType; 6] = [
        CardType::Artifact,
        CardType::Battle,
        CardType::Creature,
        CardType::Enchantment,
        CardType::Land,
        CardType::Planeswalker,
    ];

    /// The card types a player can choose when told to choose a card type
    /// other than creature (CR 205.2a).
    pub const NONCREATURE: [CardType; 8] = [
        CardType::Artifact,
        CardType::Battle,
        CardType::Enchantment,
        CardType::Instant,
        CardType::Kindred,
        CardType::Land,
        CardType::Planeswalker,
        CardType::Sorcery,
    ];
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct CardTypes {
    pub types: CardTypeSet,
}

/// A set of card types as one bit per [`CardType`]. Iterates, serializes and
/// walks in `CardType` order, as an ordered set of the types would.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CardTypeSet(u16);

const _: () = {
    assert!(CardType::VARIANTS.len() <= u16::BITS as usize);
    let mut i = 0;
    while i < CardType::VARIANTS.len() {
        assert!(CardType::VARIANTS[i] as usize == i);
        i += 1;
    }
};

impl CardTypeSet {
    #[inline]
    const fn bit(ty: CardType) -> u16 {
        1 << ty as u16
    }

    #[inline]
    pub fn contains(&self, ty: &CardType) -> bool {
        self.0 & Self::bit(*ty) != 0
    }

    /// Adds `ty`, returning whether it was absent.
    #[inline]
    pub fn insert(&mut self, ty: CardType) -> bool {
        let absent = !self.contains(&ty);
        self.0 |= Self::bit(ty);
        absent
    }

    /// Removes `ty`, returning whether it was present.
    #[inline]
    pub fn remove(&mut self, ty: &CardType) -> bool {
        let present = self.contains(ty);
        self.0 &= !Self::bit(*ty);
        present
    }

    #[inline]
    pub fn clear(&mut self) {
        self.0 = 0;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.count_ones() as usize
    }

    /// The types present, in `CardType` order.
    #[inline]
    pub fn iter(&self) -> CardTypeIter {
        CardTypeIter(self.0)
    }

    /// The types in both sets, in `CardType` order.
    pub fn intersection(&self, other: &Self) -> CardTypeIter {
        CardTypeIter(self.0 & other.0)
    }

    pub fn retain(&mut self, mut keep: impl FnMut(&CardType) -> bool) {
        for ty in self.iter() {
            if !keep(ty) {
                self.remove(ty);
            }
        }
    }
}

/// The remaining types of a [`CardTypeSet`], lowest first.
#[derive(Clone)]
pub struct CardTypeIter(u16);

impl Iterator for CardTypeIter {
    type Item = &'static CardType;

    #[inline]
    fn next(&mut self) -> Option<&'static CardType> {
        if self.0 == 0 {
            return None;
        }
        let index = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(&CardType::VARIANTS[index])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}

impl ExactSizeIterator for CardTypeIter {}

impl fmt::Debug for CardTypeSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl FromIterator<CardType> for CardTypeSet {
    fn from_iter<I: IntoIterator<Item = CardType>>(iter: I) -> Self {
        let mut set = Self::default();
        set.extend(iter);
        set
    }
}

impl<'a> FromIterator<&'a CardType> for CardTypeSet {
    fn from_iter<I: IntoIterator<Item = &'a CardType>>(iter: I) -> Self {
        iter.into_iter().copied().collect()
    }
}

impl Extend<CardType> for CardTypeSet {
    fn extend<I: IntoIterator<Item = CardType>>(&mut self, iter: I) {
        for ty in iter {
            self.insert(ty);
        }
    }
}

impl<'a> Extend<&'a CardType> for CardTypeSet {
    fn extend<I: IntoIterator<Item = &'a CardType>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

impl<const N: usize> From<[CardType; N]> for CardTypeSet {
    fn from(types: [CardType; N]) -> Self {
        types.into_iter().collect()
    }
}

impl IntoIterator for &CardTypeSet {
    type Item = &'static CardType;
    type IntoIter = CardTypeIter;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for CardTypeSet {
    type Item = CardType;
    type IntoIter = std::iter::Copied<CardTypeIter>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter().copied()
    }
}

impl serde::Serialize for CardTypeSet {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl crate::walk::Walk for CardTypeSet {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        self.iter().for_each(|ty| ty.walk(v));
    }
}

impl CardTypes {
    pub fn new(types: impl IntoIterator<Item = CardType>) -> Self {
        Self {
            types: types.into_iter().collect(),
        }
    }

    /// Creatures and kindreds share the creature subtype list (CR 205.3m).
    #[inline]
    pub fn has_creature_subtypes(&self) -> bool {
        self.is_creature() || self.types.contains(&CardType::Kindred)
    }

    #[inline]
    pub fn is_castable(&self) -> bool {
        !self.is_land() && !self.types.is_empty()
    }

    #[inline]
    pub fn is_permanent(&self) -> bool {
        self.is_creature()
            || self.is_land()
            || self.is_artifact()
            || self.is_enchantment()
            || self.is_planeswalker()
            || self.is_battle()
    }

    #[inline]
    pub fn is_non_land_permanent(&self) -> bool {
        self.is_permanent() && !self.is_land()
    }

    #[inline]
    pub fn is_non_creature_permanent(&self) -> bool {
        self.is_permanent() && !self.is_creature()
    }

    #[inline]
    pub fn is_instant_or_sorcery(&self) -> bool {
        self.types.contains(&CardType::Instant) || self.types.contains(&CardType::Sorcery)
    }

    #[inline]
    pub fn is_instant(&self) -> bool {
        self.types.contains(&CardType::Instant)
    }

    #[inline]
    pub fn is_creature(&self) -> bool {
        self.types.contains(&CardType::Creature)
    }

    #[inline]
    pub fn is_land(&self) -> bool {
        self.types.contains(&CardType::Land)
    }

    #[inline]
    pub fn is_planeswalker(&self) -> bool {
        self.types.contains(&CardType::Planeswalker)
    }

    #[inline]
    pub fn is_enchantment(&self) -> bool {
        self.types.contains(&CardType::Enchantment)
    }

    #[inline]
    pub fn is_artifact(&self) -> bool {
        self.types.contains(&CardType::Artifact)
    }

    #[inline]
    pub fn is_kindred(&self) -> bool {
        self.types.contains(&CardType::Kindred)
    }

    #[inline]
    pub fn is_battle(&self) -> bool {
        self.types.contains(&CardType::Battle)
    }
}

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
pub struct ManaAbility {
    pub mana: Mana,
}

/// A triggered mana ability (CR 605.1b): "Whenever [who] taps a
/// [predicate] for mana, [that player] adds [output]." It triggers when a
/// mana ability with the permanent's own {T} in its cost resolves and
/// produces mana (CR 106.12, 106.12a) and resolves immediately after that
/// ability, off the stack (CR 605.4a). The tapping player receives the mana,
/// whoever controls this ability.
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
pub struct TriggeredManaAbility {
    /// Who taps, relative to this ability's controller: `You` for
    /// "whenever you tap", `AnyPlayer` for "whenever a player taps".
    pub who: crate::ability::Actor,
    /// Only the permanent this Aura enchants taps it ("whenever enchanted
    /// land is tapped for mana"); `predicate` still filters it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub enchanted: bool,
    pub predicate: CardPredicate,
    pub output: TriggeredManaOutput,
}

/// What a triggered mana ability adds.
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
pub enum TriggeredManaOutput {
    /// "add an additional {G}" (Badgermole Cub).
    Fixed(Mana),
    /// "taps a land for {C}, add an additional {C}" (Ultima): adds `mana`
    /// only when the triggering production included `produced` mana, once
    /// however much of it there was (CR 106.12a).
    FixedIfProduced { produced: Color, mana: Mana },
    /// "adds one mana of any type that [permanent] produced" (Heartbeat of
    /// Spring): one mana of a type, colorless included, among the mana the
    /// triggering ability actually produced (CR 106.12a). The tapping player
    /// chooses when it produced more than one type.
    OneProducedType,
    /// "add an additional one mana of the chosen color" (Shimmerwilds
    /// Growth). The engine resolves it to `Fixed` from the source's entry
    /// choice when the trigger is read; unresolved it adds nothing.
    ChosenColor,
}

impl TriggeredManaOutput {
    /// Each mana this output can add after `produced`; empty after a
    /// production of no mana, which triggers nothing (CR 106.12a).
    pub fn alternatives(&self, produced: &Mana) -> Vec<Mana> {
        if produced.total() == 0 {
            return Vec::new();
        }
        match self {
            Self::ChosenColor => Vec::new(),
            Self::Fixed(mana) => vec![mana.clone()],
            Self::FixedIfProduced {
                produced: wanted,
                mana,
            } => {
                let slot = *wanted as usize;
                if produced.unrestricted_colors()[slot] + produced.restricted_colors()[slot] == 0 {
                    Vec::new()
                } else {
                    vec![mana.clone()]
                }
            }
            Self::OneProducedType => {
                let restricted = produced.restricted_colors();
                let unrestricted = produced.unrestricted_colors();
                (0..6)
                    .filter(|&slot| unrestricted[slot] != 0 || restricted[slot] != 0)
                    .map(|slot| {
                        let mut mana = Mana::default();
                        mana.mana[slot] = 1;
                        mana
                    })
                    .collect()
            }
        }
    }
}

/// The keyword vocabulary, `Variant => serialized_name` in serialization
/// order: calls `$callback! { .. }` with the list. The enum, its storage
/// capacity and every per-keyword mirror (observation data, the Python
/// `Keywords` class) expand from this one declaration. Append variants to
/// preserve serde variant indices and present-keyword ordering; the first
/// fourteen have fixed policy columns.
#[macro_export]
macro_rules! for_each_keyword {
    ($callback:ident) => {
        $callback! {
            Flying => flying,
            Reach => reach,
            Haste => haste,
            /// CR 702.8 — May be cast any time the controller could cast an
            /// instant.
            Flash => flash,
            Vigilance => vigilance,
            Trample => trample,
            FirstStrike => first_strike,
            DoubleStrike => double_strike,
            Deathtouch => deathtouch,
            Lifelink => lifelink,
            Defender => defender,
            Menace => menace,
            /// CR 702.11 — Can't be the target of spells or abilities
            /// opponents control.
            Hexproof => hexproof,
            Indestructible => indestructible,
            Changeling => changeling,
            SplitSecond => split_second,
            /// CR 702.145b — Enters transformed at night, transforms as it
            /// becomes night, and transforms no other way.
            Daybound => daybound,
            /// CR 702.145e — Transforms as it becomes day, and transforms no
            /// other way.
            Nightbound => nightbound,
            /// CR 702.195a — If its controller controls three or more
            /// artifacts, legendaries and/or Sagas, they have an enduring
            /// story for the rest of the game.
            Storied => storied,
            /// CR 702.18 — Can't be the target of spells or abilities.
            Shroud => shroud,
            /// CR 702.179a — If a player controls a permanent with start your
            /// engines! and has no speed, their speed becomes 1.
            StartYourEngines => start_your_engines,
            /// CR 702.80a — Damage this deals to a creature is dealt as
            /// `-1/-1` counters instead of being marked.
            Wither => wither,
            /// CR 702.147a — Can't block, and when it attacks it is
            /// sacrificed at end of combat.
            Decayed => decayed,
            /// CR 702.90 — Damage this deals to a creature is dealt as
            /// `-1/-1` counters, and to a player as poison counters.
            Infect => infect,
            /// CR 702.62a — Exiled with time counters, its owner removes one
            /// each upkeep and may cast it free once the last is gone.
            Suspend => suspend,
            /// CR 702.88a — Cast from hand, this spell is exiled as it
            /// resolves and its owner may cast it free at their next upkeep.
            Rebound => rebound,
            /// CR 702.40a — When this spell is cast, it is copied for each other
            /// spell cast before it this turn.
            Storm => storm,
            /// CR 702.28b — Can be blocked only by creatures with shadow, and
            /// can block only creatures with shadow.
            Shadow => shadow,
            /// CR 702.36b — Can't be blocked except by artifact creatures
            /// and/or black creatures.
            Fear => fear,
        }
    };
}

macro_rules! keyword_enum {
    ($( $(#[$meta:meta])* $variant:ident => $name:ident ),+ $(,)?) => {
        /// A parameterless keyword ability (CR 702), held in a [`Keywords`] set.
        /// Parameterized keywords (ward, firebending) have their own rules types.
        #[derive(managym_state_derive::Authoring, managym_state_derive::CatalogBin, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize, crate::walk::Walk)]
        #[serde(rename_all = "snake_case")]
        pub enum Keyword {
            $( $(#[$meta])* $variant, )+
        }

        impl Keyword {
            /// Every keyword, in serialization order.
            pub const ALL: [Keyword; Self::NAMES.len()] = [$(Self::$variant),+];
            pub const NAMES: &'static [&'static str] = &[$(stringify!($name)),+];

            /// The serialized name, as learning tokens and effect facts name it.
            pub const fn name(self) -> &'static str {
                match self { $(Self::$variant => stringify!($name)),+ }
            }

            /// The keyword serialized as `name`.
            pub fn named(name: &str) -> Option<Keyword> {
                Self::ALL.into_iter().find(|keyword| keyword.name() == name)
            }
        }
    };
}

for_each_keyword!(keyword_enum);

impl Keyword {
    /// The keyword as printed on a card (`first strike`).
    pub fn printed(self) -> &'static str {
        match self {
            Keyword::FirstStrike => "first strike",
            Keyword::DoubleStrike => "double strike",
            other => other.name(),
        }
    }
}

/// Internal ordinal storage; its array grows at compile time with the vocabulary.
/// Keeping it inline preserves `Keywords: Copy` without allocating per permanent.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct KeywordBits<const WORDS: usize>([u64; WORDS]);

impl<const WORDS: usize> Default for KeywordBits<WORDS> {
    fn default() -> Self {
        Self([0; WORDS])
    }
}

impl<const WORDS: usize> KeywordBits<WORDS> {
    #[inline]
    fn has(self, index: usize) -> bool {
        self.0[index / 64] & (1_u64 << (index % 64)) != 0
    }

    fn insert(&mut self, index: usize) {
        self.0[index / 64] |= 1_u64 << (index % 64);
    }

    fn without(self, removed: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & !removed.0[i]))
    }

    fn union(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] | other.0[i]))
    }
}

/// A set of keywords. Serialized as the sequence of the keywords present, in
/// [`Keyword::ALL`] order (as `Counters` lists its present kinds), so a
/// definition's content digest and learning tokens carry only what the set
/// holds and a new keyword changes no other card's encoding.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Keywords(KeywordBits<{ Keyword::ALL.len().div_ceil(64) }>);

impl Keywords {
    /// Exactly these keywords.
    pub fn of(keywords: &[Keyword]) -> Self {
        let mut result = Self::default();
        for &keyword in keywords {
            result.insert(keyword);
        }
        result
    }

    #[inline]
    pub fn has(self, keyword: Keyword) -> bool {
        self.0.has(keyword as usize)
    }

    pub fn insert(&mut self, keyword: Keyword) {
        self.0.insert(keyword as usize);
    }

    pub fn remove(&mut self, keyword: Keyword) {
        *self = self.without(Keywords::of(&[keyword]));
    }

    /// The keywords present, in [`Keyword::ALL`] order.
    pub fn iter(self) -> impl Iterator<Item = Keyword> {
        Keyword::ALL
            .into_iter()
            .filter(move |keyword| self.has(*keyword))
    }

    /// The names of the keywords present (as the learning tokens name them),
    /// in [`Keyword::ALL`] order.
    pub fn names(self) -> Vec<&'static str> {
        self.iter().map(Keyword::name).collect()
    }

    /// These keywords less those in `removed`.
    pub fn without(self, removed: Keywords) -> Keywords {
        Keywords(self.0.without(removed.0))
    }

    /// The keywords in both sets.
    pub fn intersection(self, other: Keywords) -> Keywords {
        self.without(self.without(other))
    }

    /// Keyword-set union (printed keywords plus until-EOT grants).
    pub fn union(self, other: Keywords) -> Keywords {
        Keywords(self.0.union(other.0))
    }
}

impl fmt::Debug for Keywords {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl serde::Serialize for Keywords {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl<'de> serde::Deserialize<'de> for Keywords {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let keywords = Vec::<Keyword>::deserialize(deserializer)?;
        Ok(Self::of(&keywords))
    }
}

/// Which battlefield permanents a static ability applies to.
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
pub enum StaticScope {
    /// Matching permanents in the current layer context.
    Matching {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        predicate: Box<CardPredicate>,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        another: bool,
    },
    /// The source permanent itself ("This creature gets +1/+1 as long as
    /// ..." — First-Time Flyer).
    This,
    /// "Equipped creature" / "enchanted creature": the exact creature the
    /// source Equipment or Aura is attached to.
    Attached,
    /// "[predicate] attached to this permanent" (Cloud, Midgar Mercenary's
    /// "an Equipment attached to it"): any permanent matching `predicate`
    /// currently attached to the source permanent, regardless of controller.
    AttachedToThis(Box<CardPredicate>),
    /// "[predicate] spells you control" (Lo and Li's Lesson spells): stack
    /// spells only, read by `Game::spell_keywords`; no permanent matches.
    SpellsYouControl(CardPredicate),
    /// "All cards that aren't on the battlefield, spells, and permanents"
    /// (Painter's Servant): every permanent, plus every card in any other
    /// zone and every spell, whoever controls it (CR 611.3a, 400.11). The
    /// battlefield part is an ordinary layer target; the rest is read through
    /// the board's `global_added_colors`.
    AllObjects,
    /// "Creatures attacking you" (Boarded Window): matching permanents whose
    /// combat defender is the source's controller. A creature attacking a
    /// planeswalker or battle that player controls is not attacking them
    /// (CR 506.3, 508.1b).
    AttackingYou(CardPredicate),
    /// "Each creature that's attacking one of your opponents": matching
    /// permanents whose combat defender is an opponent of the source's
    /// controller, not an opponent's planeswalker or battle (CR 508.1b).
    AttackingOpponent(CardPredicate),
    /// "Creatures attacking enchanted player" (Curse of Hospitality): each
    /// attacking creature whose declared attack target is the player the
    /// source Aura enchants, not a planeswalker or battle (CR 506.2).
    AttackingEnchantedPlayer,
}

impl StaticScope {
    pub fn matching(whose: Whose, predicate: CardPredicate, another: bool) -> Self {
        Self::Matching {
            whose,
            predicate: Box::new(predicate),
            another,
        }
    }

    /// Predicate for exactly this ownership and control scope, including the source.
    pub fn inclusive_predicate(&self, whose: Whose) -> Option<&CardPredicate> {
        match self {
            Self::Matching {
                whose: restriction,
                predicate,
                another: false,
            } if *restriction == whose => Some(predicate),
            _ => None,
        }
    }

    pub fn all(predicate: CardPredicate) -> Self {
        Self::matching(Whose::ANY, predicate, false)
    }

    pub fn other(predicate: CardPredicate) -> Self {
        Self::matching(Whose::ANY, predicate, true)
    }

    pub fn you_control(predicate: CardPredicate) -> Self {
        Self::matching(Whose::controlled_by(Actor::You), predicate, false)
    }

    pub fn other_you_control(predicate: CardPredicate) -> Self {
        Self::matching(Whose::controlled_by(Actor::You), predicate, true)
    }

    pub fn opponents_control(predicate: CardPredicate) -> Self {
        Self::matching(Whose::controlled_by(Actor::Opponent), predicate, false)
    }
}

/// A static type-adding effect (CR 613.1d layer 4): "[scope] are [types] in
/// addition to their other types [as long as condition]" (Toph, the First
/// Metalbender; War Balloon's "as long as it has three or more fire counters
/// on it, it's an artifact creature"). It grants no abilities. Scopes read
/// the current layer context, and the condition is asked of the source
/// permanent. Dependency ordering accounts for changes to those reads.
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
pub struct StaticTypeGrant {
    pub scope: StaticScope,
    pub types: Vec<CardType>,
    /// Subtypes added with them ("is an Avatar in addition to its other
    /// types").
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub subtypes: Vec<String>,
    /// "as long as ...", asked of the source's controller with the source as
    /// its permanent; absent for an unconditional grant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<Condition>,
}

/// "Enchanted creature loses all abilities and is a [creature_types] with base
/// power and toughness P/T named [named]" (Honest Work): one effect across
/// layers 1, 4, 6 and 7b (CR 613.1) on the exact attached creature. It
/// replaces the creature's creature types and names, keeps its card types,
/// supertypes and other subtypes, and leaves the source's own grants
/// (`attached_grants`) as its only activated abilities.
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
pub struct SetCharacteristics {
    /// The name it sets: a rules value, unlike a definition's own `name`, so
    /// it reaches the learning tokens.
    pub named: String,
    pub creature_types: Vec<String>,
    pub power: i32,
    pub toughness: i32,
}

/// A static keyword grant (CR 613.1f layer 6): "[scope] have [keywords]
/// [as long as condition]". Applies only while the source is on the
/// battlefield. Scopes read the current layer context; dependency ordering
/// accounts for another effect changing their matches.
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
pub struct StaticKeywordGrant {
    pub scope: StaticScope,
    pub condition: Option<Condition>,
    pub keywords: Keywords,
}

/// [`StaticAbility::SetsLandType`]: matching lands become `subtype` (CR 305.7),
/// always (Magus of the Moon) or while the condition holds for the source
/// (Zhao, the Moon Slayer: "as long as Zhao has a conqueror counter on it").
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
pub struct StaticLandType {
    pub predicate: CardPredicate,
    pub subtype: String,
    /// A source question (counters): asked with the source as its permanent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<Condition>,
}

/// A static triggered-ability grant (CR 613.1f layer 6): "[scope] have
/// [ability]". Each covered permanent is the source of its own occurrences.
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
pub struct StaticTriggeredGrant {
    pub scope: StaticScope,
    pub ability: Box<Ability>,
}

/// A static rule-changing restriction: "[scope] can't attack or block",
/// "[scope] doesn't untap during its controller's untap step". Applies only
/// while the source is on the battlefield.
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
pub struct StaticRestriction {
    pub scope: StaticScope,
    pub kind: Restriction,
    /// "... unless [condition]" for the source's controller (The Lion-Turtle).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unless: Option<Condition>,
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    strum::EnumDiscriminants,
    strum::IntoStaticStr,
    strum::VariantNames,
    crate::walk::Walk,
)]
#[strum(const_into_str)]
#[strum_discriminants(vis(pub(self)))]
pub enum Restriction {
    CantActivateNonmanaAbilities,
    /// CR 508.1c, 509.1b.
    CantAttackOrBlock,
    /// CR 502.3.
    DoesntUntap,
    /// CR 101.2, 122.1d: it can't become untapped by any means.
    CantBecomeUntapped,
    /// No creature can be declared as its blocker (CR 509.1b).
    CantBeBlocked,
    /// "Can't be blocked by more than one creature" (CR 509.1b).
    CantBeBlockedByMoreThanOne,
    /// "Can't be blocked except by N or more creatures" (CR 509.1b); menace is N = 2.
    MinBlockers(u8),
    /// No more than one declared creature can attack this permanent each combat.
    CantBeAttackedByMoreThanOne,
    /// "Attacks each combat if able" (CR 508.1d): a requirement on the
    /// attack declaration, obeyed whenever the creature can attack.
    AttacksEachCombat,
    /// "[scope] can't block" without an attacker predicate (CR 509.1b). Author
    /// "This creature can't block" as `StaticAbility::restriction(StaticScope::This,
    /// Restriction::CantBlock)`.
    CantBlock,
    /// "Blocks each combat if able" (CR 509.1c).
    BlocksEachCombat,
    /// "Can't attack alone" (CR 508.1c, 506.5): it may be declared only
    /// alongside another creature declared in the same step.
    CantAttackAlone,
    /// "Can't attack" (CR 508.1c), checked only as attackers are declared.
    CantAttack,
    /// "Can't attack you" (CR 508.1c): the source's controller is not a legal
    /// defender, though planeswalkers they control still are (CR 506.3).
    CantAttackYou,
    /// "Can't block creatures you control" (CR 509.1b), "you" being the
    /// source's controller.
    CantBlockYourCreatures,
    /// "Its activated abilities can't be activated" (CR 602.5): mana
    /// abilities included, unlike `CantActivateNonmanaAbilities`.
    CantActivateAbilities,
    /// "Must be blocked if able" (CR 509.1c).
    MustBeBlocked,
    /// Every creature able to block it does so (CR 509.1c).
    MustBeBlockedByAllAble,
    /// It can't be declared as a defender (CR 508.1b-c). A creature already
    /// attacking it, or put onto the battlefield attacking, is unaffected.
    CantBeAttacked,
    /// "Can't have counters put on it" (CR 101.2, 122.6): placing, moving and
    /// paying with counters all fail; counters already there stay.
    CantHaveCountersPutOnIt,
    /// "Can't be sacrificed" (CR 101.2, 701.21a): no cost can sacrifice it,
    /// and an instruction to sacrifice it does nothing.
    CantBeSacrificed,
    /// "Can't be beamed up" (CR 702.196b): it can't be returned to pay a
    /// beam me up cost. It can still be returned any other way.
    CantBeBeamedUp,
    /// "Permanents can't phase in" (CR 702.26, 101.2): while any phased-in
    /// permanent has it, nothing phases in. Read from the phased-in battlefield
    /// because the permanents it holds back don't exist (CR 702.26d).
    CantPhaseIn,
}

impl Restriction {
    pub const ALL: [Self; <Self as strum::VariantNames>::VARIANTS.len()] = [
        Self::CantActivateNonmanaAbilities,
        Self::CantAttackOrBlock,
        Self::DoesntUntap,
        Self::CantBecomeUntapped,
        Self::CantBeBlocked,
        Self::CantBeBlockedByMoreThanOne,
        Self::MinBlockers(3),
        Self::CantBeAttackedByMoreThanOne,
        Self::AttacksEachCombat,
        Self::CantBlock,
        Self::BlocksEachCombat,
        Self::CantAttackAlone,
        Self::CantAttack,
        Self::CantAttackYou,
        Self::CantBlockYourCreatures,
        Self::CantActivateAbilities,
        Self::MustBeBlocked,
        Self::MustBeBlockedByAllAble,
        Self::CantBeAttacked,
        Self::CantHaveCountersPutOnIt,
        Self::CantBeSacrificed,
        Self::CantBeBeamedUp,
        Self::CantPhaseIn,
    ];

    pub const fn name(self) -> &'static str {
        self.into_str()
    }

    /// Bit for the kind of restriction, independent of its payload.
    pub fn bit(self) -> u32 {
        const { assert!(Restriction::ALL.len() <= u32::BITS as usize) };
        1 << RestrictionDiscriminants::from(self) as u32
    }
}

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
pub enum DamageTransform {
    Double,
    /// "It deals triple that damage instead" (CR 614.1a).
    Triple,
    Add(Box<EffectValue>),
    Prevent(u32),
    PreventAll,
    /// "Prevent that damage and remove that many `kind` counters from it",
    /// applicable only while the damaged permanent has a `kind` counter
    /// (CR 615.1a). The removal commits with the damage's simultaneous
    /// event, so damage from several sources at once removes counters once.
    /// "When one or more counters are removed from this creature this way,
    /// [then]" triggers once for that event with X the number removed.
    PreventAndRemoveCounters {
        kind: CounterKind,
        then: Vec<Effect>,
    },
    /// "If damage would be dealt to [recipient], prevent that damage. This
    /// deals that much damage to this permanent instead": a redirection
    /// (CR 614.9) that survives "damage can't be prevented" and applies only
    /// while the source is still on the battlefield.
    RedirectToSource,
    /// "If a source would deal damage to a permanent, heal it first": the
    /// permanent's previously marked damage is removed as the batch commits,
    /// before that batch's own damage is marked (heal is not prevention,
    /// so it still applies when damage can't be prevented). Applies only to
    /// damage that is actually dealt (more than zero).
    HealPriorDamage,
    /// "Prevent that damage and put that many `kind` counters on it"
    /// (CR 615.1a): applicable to damage dealt to a permanent, and the
    /// counters are put as the damage's simultaneous event commits.
    PreventAndAddCounters {
        kind: CounterKind,
    },
    /// "If damage would be dealt to you, it's dealt to the creature this
    /// Aura enchants instead" (CR 614.9): a redirection that survives
    /// "damage can't be prevented" and fails closed while unattached.
    RedirectToAttached,
    /// "The next time [a source] would deal damage to [you], prevent that
    /// damage. When damage is prevented this way, [then]" (CR 615.1a): the
    /// effect ends once it applies, and `then` is a reflexive trigger (CR
    /// 603.12) whose amount is the damage prevented and whose player is the
    /// prevented source's controller.
    PreventNext {
        then: Vec<Effect>,
    },
}

impl DamageTransform {
    pub fn add(amount: EffectValue) -> Self {
        Self::Add(Box::new(amount))
    }

    /// Whether this is a prevention effect (CR 615.1), which can't apply
    /// while damage can't be prevented (CR 615.12).
    pub fn prevents(&self) -> bool {
        match self {
            Self::Prevent(_)
            | Self::PreventAll
            | Self::PreventAndRemoveCounters { .. }
            | Self::PreventAndAddCounters { .. }
            | Self::PreventNext { .. } => true,
            Self::Double
            | Self::Triple
            | Self::Add(_)
            | Self::RedirectToSource
            | Self::RedirectToAttached
            | Self::HealPriorDamage => false,
        }
    }
}

impl ReplacementEffect {
    /// Whether this is a skip that makes `player` pass over `what`, with `who`
    /// read against `you`.
    pub fn skips(&self, you: PlayerId, player: PlayerId, what: Skipped) -> bool {
        matches!(self, Self::Skip { who, what: skipped }
            if *skipped == what && who.includes(you, player))
    }

    /// A "you may" replacement, which its affected player can decline.
    pub fn is_optional(&self) -> bool {
        matches!(
            self,
            Self::ReplaceTokenCreation { optional: true, .. }
                | Self::DiscardedInstead { optional: true, .. }
        )
    }

    /// The variant's rules name, independent of its parameters.
    pub const fn name(&self) -> &'static str {
        self.into_str()
    }

    /// This object enters the battlefield tapped (CR 614.1c).
    pub fn enters_tapped() -> Self {
        Self::EntersTapped {
            on: EntryScope::This,
        }
    }

    /// If this permanent would die, exile it instead (CR 700.4).
    pub const fn exile_this_instead_of_dying() -> Self {
        Self::GraveyardInstead {
            what: GraveyardMover::ThisPermanent,
            to: ReplacementZone::Exile,
            counter: None,
        }
    }

    /// Whether this replacement prevents damage (CR 615.1).
    pub fn prevents_damage(&self) -> bool {
        match self {
            Self::ModifyDamage { transform, .. } => transform.prevents(),
            _ => false,
        }
    }

    /// Whether this is a shield counter's damage prevention (CR 122.1c).
    pub fn removes_shield_counter(&self) -> bool {
        matches!(
            self,
            Self::ModifyDamage {
                transform: DamageTransform::PreventAndRemoveCounters {
                    kind: CounterKind::Shield,
                    ..
                },
                ..
            }
        )
    }
}

/// What a skip passes over (CR 500.11, 614.10): it has no turn-based actions,
/// triggers or priority.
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
pub enum Skipped {
    Step(crate::ability::TurnStep),
    CombatPhases,
    ExtraTurn,
    /// One whole turn, ordinary or extra (CR 614.10a). Each record on a
    /// player skips one turn and is spent by it.
    Turn,
}

/// Which object a graveyard replacement applies to (CR 400.6).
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
pub enum GraveyardMover {
    This,
    ThisPermanent,
    /// A card (or a card or token, when `include_tokens` is set) put into a
    /// graveyard from anywhere, filtered by `whose` (the graveyard's owner,
    /// CR 400.3, or a permanent's or spell's controller) and `predicate`.
    Matching {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        predicate: Box<CardPredicate>,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        include_tokens: bool,
    },
}

impl GraveyardMover {
    /// Matching cards (never tokens) put into a graveyard from anywhere.
    pub fn cards(whose: Whose, predicate: CardPredicate) -> Self {
        Self::Matching {
            whose,
            predicate: Box::new(predicate),
            include_tokens: false,
        }
    }

    /// Matching cards put into any graveyard from anywhere (Dryad Militant).
    pub fn all_cards(predicate: CardPredicate) -> Self {
        Self::cards(Whose::ANY, predicate)
    }

    /// Matching cards or tokens put into a graveyard from anywhere
    /// (Rest in Peace).
    pub fn cards_or_tokens(whose: Whose, predicate: CardPredicate) -> Self {
        Self::Matching {
            whose,
            predicate: Box::new(predicate),
            include_tokens: true,
        }
    }

    /// "A card or token [owner] owns" (Necrodominance, Hades), relative to the
    /// source's controller.
    pub fn cards_or_tokens_owned_by(owner: Actor) -> Self {
        Self::cards_or_tokens(Whose::owned_by(owner), CardPredicate::default())
    }
}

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
pub enum ReplacementZone {
    Exile,
    OwnerLibrary {
        /// An unspecified position shuffles the card into the library.
        #[serde(skip_serializing_if = "Option::is_none")]
        end: Option<crate::ability::LibraryEnd>,
        /// Reveal the card before it is shuffled into the library.
        reveal: bool,
    },
}

/// Which prospective permanent an entry replacement affects (CR 614.12).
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
pub enum EntryScope {
    This,
    /// A battlefield source modifies another permanent's entry.
    Matching {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        predicate: Box<CardPredicate>,
    },
    /// Matching permanents entering under the player this Aura enchants (CR 303.4).
    EnchantedPlayer(Box<CardPredicate>),
}

impl EntryScope {
    pub fn matching(whose: Whose, predicate: CardPredicate) -> Self {
        Self::Matching {
            whose,
            predicate: Box::new(predicate),
        }
    }

    pub fn all(predicate: CardPredicate) -> Self {
        Self::matching(Whose::ANY, predicate)
    }

    pub fn opponents_control(predicate: CardPredicate) -> Self {
        Self::matching(Whose::controlled_by(Actor::Opponent), predicate)
    }

    pub fn enchanted_player(predicate: CardPredicate) -> Self {
        Self::EnchantedPlayer(Box::new(predicate))
    }

    pub fn other_you_control(predicate: CardPredicate) -> Self {
        Self::matching(Whose::controlled_by(Actor::You), predicate)
    }
}

/// Which permanent enters as whose copy (CR 614.12, 707.5).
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
pub enum EntryCopyScope {
    /// This permanent may copy a matching model chosen by its controller.
    This(ObjectClause),
    /// Matching permanents enter as copies of this battlefield source.
    Matching {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        predicate: Box<CardPredicate>,
    },
}

impl EntryCopyScope {
    pub fn matching(whose: Whose, predicate: CardPredicate) -> Self {
        Self::Matching {
            whose,
            predicate: Box::new(predicate),
        }
    }

    pub fn other_you_control(predicate: CardPredicate) -> Self {
        Self::matching(Whose::controlled_by(Actor::You), predicate)
    }
}

/// A damage source filter, relative to the replacement's source permanent.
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
pub enum DamageSource {
    Matching {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        #[serde(skip_serializing_if = "Option::is_none")]
        predicate: Option<Box<CardPredicate>>,
    },
    This,
    /// Damage dealt by the permanent the replacement's source is attached to.
    Attached,
    /// "A source of your choice" (CR 609.7a): the source the enclosing
    /// `ChooseDamageSource` picked, pinned to `Exact` as the effect is created.
    Selected,
    /// The chosen source of damage (CR 609.7a).
    #[author(runtime)]
    Exact(#[serde(serialize_with = "crate::game_object::exact")] crate::game_object::ObjectId),
}

impl DamageSource {
    pub fn any() -> Self {
        Self::controlled_by(Actor::AnyPlayer)
    }

    pub fn controlled_by(actor: Actor) -> Self {
        Self::Matching {
            whose: Whose::controlled_by(actor),
            predicate: None,
        }
    }

    pub fn matching(whose: Whose, predicate: CardPredicate) -> Self {
        Self::Matching {
            whose,
            predicate: (predicate != CardPredicate::default()).then(|| Box::new(predicate)),
        }
    }

    pub fn predicate(&self) -> Option<&CardPredicate> {
        match self {
            Self::Matching { predicate, .. } => predicate.as_deref(),
            Self::This | Self::Attached | Self::Selected | Self::Exact(_) => None,
        }
    }
}

/// A damage recipient, relative to the replacement's source.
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
pub enum DamageRecipient {
    This,
    Matching {
        #[serde(skip_serializing_if = "Option::is_none")]
        players: Option<Actor>,
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        #[serde(skip_serializing_if = "Option::is_none")]
        permanents: Option<Box<CardPredicate>>,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        another: bool,
    },
}

impl DamageRecipient {
    pub fn any() -> Self {
        Self::player_or_their_permanents(Actor::AnyPlayer)
    }

    pub fn player_or_their_permanents(actor: Actor) -> Self {
        Self::player_or_permanents(
            actor,
            Whose::controlled_by(actor),
            CardPredicate::default(),
            false,
        )
    }

    pub fn player(actor: Actor) -> Self {
        Self::Matching {
            players: Some(actor),
            whose: Whose::ANY,
            permanents: None,
            another: false,
        }
    }

    pub fn permanents(whose: Whose, predicate: CardPredicate, another: bool) -> Self {
        Self::Matching {
            players: None,
            whose,
            permanents: Some(Box::new(predicate)),
            another,
        }
    }

    pub fn player_or_permanents(
        players: Actor,
        whose: Whose,
        predicate: CardPredicate,
        another: bool,
    ) -> Self {
        Self::Matching {
            players: Some(players),
            whose,
            permanents: Some(Box::new(predicate)),
            another,
        }
    }

    pub fn permanent_predicate(&self) -> Option<&CardPredicate> {
        match self {
            Self::Matching { permanents, .. } => permanents.as_deref(),
            Self::This => None,
        }
    }
}

/// Which catalog names a naming prompt may offer (CR 201.4).
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub enum NameFilter {
    #[default]
    Any,
    /// Artifact card names.
    ArtifactOnly,
    /// Names of cards that are not lands.
    Nonland,
    /// Land card names.
    Land,
}

impl NameFilter {
    pub fn is_any(&self) -> bool {
        *self == Self::Any
    }

    /// The words that narrow "a card name", with their article.
    pub fn qualifier(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Any => None,
            Self::ArtifactOnly => Some(("an", "artifact")),
            Self::Nonland => Some(("a", "nonland")),
            Self::Land => Some(("a", "land")),
        }
    }
}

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
#[serde(rename = "EntryChoiceKind")]
pub enum ValueChoiceKind {
    Color,
    CreatureType,
    /// "Choose Elemental, Elf, Faerie, Giant, Goblin, Kithkin, Merfolk, or
    /// Treefolk" (CR 205.3m): the answer is an ordinary creature type.
    LorwynCreatureType,
    /// "Choose a [filter] card name" (CR 201.4).
    CardName {
        #[author(default)]
        #[serde(skip_serializing_if = "NameFilter::is_any")]
        filter: NameFilter,
    },
    /// "Choose a card type other than creature" (CR 205.2a).
    NoncreatureCardType,
    /// "Choose a basic land type" (CR 305.6).
    BasicLandType,
    Opponent,
    /// "Choose a number between `min` and `max`" (CR 608.2d), inclusive.
    Number {
        min: u8,
        max: u8,
    },
    /// "Pay any amount of life" (CR 119.4): a number from zero to the life
    /// the chooser can pay, paid as it is chosen. Positive amounts need a
    /// life total that can change (CR 119.8).
    LifeToPay,
    /// "Choose odd or even" (CR 107.1b).
    Parity,
    /// One instance of riot (CR 702.136a): a +1/+1 counter or haste. The
    /// answer applies to the entry at once and is never stored as a choice.
    Riot,
    /// "As this enchantment enters, choose <A> or <B>": the anchor words in
    /// printed order (CR 207.2c, 614.12c).
    AnchorWord(Vec<String>),
}

/// What a permanent's controller does as it transforms.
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
pub enum TransformAction {
    /// "You get an emblem" (CR 114.4).
    CreateEmblem {
        #[serde(rename = "emblem_key")]
        emblem: String,
    },
    /// "Choose an opponent": in a two-seat game, the other player. The
    /// answer replaces whatever this permanent chose before.
    ChooseOpponent,
}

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
pub enum EntryUnless {
    Condition(Condition),
    Pay(PaymentCost),
}

/// What `ReplaceTokenCreation` creates in place of each replaced token.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    crate::walk::Walk,
)]
pub enum TokenReplacement {
    /// The token definition with this `token.*` key.
    #[serde(rename = "token_name")]
    Token(String),
    /// A copy of the object this permanent is attached to (CR 707.2), read
    /// as the replacement applies.
    CopyOfAttached,
}

/// Declarative replacement/prevention effects supported by the curated
/// proposed-event slice (CR 614-616).
///
/// The event pipeline rechecks applicability after each replacement and retains
/// each exact source/definition identity so it applies once per event.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    strum::IntoStaticStr,
    crate::walk::Walk,
)]
#[strum(const_into_str)]
#[cfg_attr(test, derive(strum::VariantNames))]
#[author(tag = "replace")]
pub enum ReplacementEffect {
    /// "As long as [condition], [replacement]" (Max speed, CR 702.178a).
    /// Only wraps replacements a permanent or emblem applies while it is on
    /// the battlefield or in the command zone.
    ActiveIf {
        active_if: Condition,
        effect: Box<ReplacementEffect>,
    },
    AsEntersChoose {
        kind: ValueChoiceKind,
        look_at_opponent_hand: bool,
    },
    /// "If a [predicate] matching [whose] would die, exile it instead"
    /// (CR 614.6): applies while this permanent is on the battlefield.
    /// `then` is "When you do, [effects]": a reflexive trigger of this
    /// permanent, created only when the replaced move puts the creature in
    /// exile (CR 603.12).
    ExileIfWouldDie {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        predicate: CardPredicate,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        then: Vec<Effect>,
        /// The exiled card is linked to this permanent (CR 607.2a).
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        linked: bool,
        /// "and you gain N life": the replacement's controller gains it as
        /// the creature is exiled, with no stack (CR 614.6).
        #[serde(skip_serializing_if = "crate::is_zero")]
        gain_life: i32,
    },
    GraveyardInstead {
        what: GraveyardMover,
        to: ReplacementZone,
        /// "Exile it with a [counter] on it instead" (CR 122.1): the moved
        /// card enters its new zone with this counter.
        #[serde(skip_serializing_if = "Option::is_none")]
        counter: Option<crate::permanent::CounterKind>,
    },
    /// "If it would [leave], exile it instead": replaces a departure from the
    /// stack or the battlefield to any other zone (CR 702.84a, 122.1h).
    ExileInstead,
    /// "Exile that card with a [counter] on it instead of putting it into
    /// your graveyard as it resolves" (CR 608.2n, 614.1a): only the resolved
    /// spell's own move, never a counter or a fizzle.
    ExileOnResolve {
        counter: CounterKind,
    },
    /// A discard goes to `to` instead of the graveyard (CR 701.9c, 614.1a)
    /// when an effect `by` this player causes it.
    DiscardedInstead {
        by: super::ability::Actor,
        to: ZoneType,
        /// A permanent's rule over every card its controller discards,
        /// rather than the discarded card's own.
        #[author(default = false)]
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        yours: bool,
        /// "You may": declining spends it for this discard (CR 614.5).
        #[author(default = false)]
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        optional: bool,
    },
    EntersPrepared,
    /// "As this enters, [exile/sacrifice] any number of [what]" (CR 614.1c),
    /// including devour (CR 702.82a-c). The moves are simultaneous with the
    /// entry (CR 614.12a), and exiled cards are linked to the permanent that
    /// arrives (CR 607.2a). It enters with `counters_per_object` for each
    /// object moved.
    AsEntersMove {
        what: super::ability::ObjectClause,
        how: super::payment::How,
        #[serde(skip_serializing_if = "Option::is_none")]
        max: Option<EffectValue>,
        #[serde(skip_serializing_if = "Option::is_none")]
        counters_per_object: Option<(CounterKind, u8)>,
    },
    /// "If [who] would draw a card, [effects] instead" (CR 614.1a, 614.6):
    /// each card drawn is its own event (CR 121.2), and a replaced draw is
    /// no draw, so an empty library loses nothing (CR 121.4). The effects
    /// run as the source's controller. With `except_first_in_draw_step`
    /// the first card the affected player draws in each of their draw steps
    /// is drawn normally (Bard, King of Dale).
    DrawInstead {
        who: super::ability::Actor,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        except_first_in_draw_step: bool,
        effects: Vec<Effect>,
    },
    /// "If a creature matching [whose] would connive, [effects] instead"
    /// (CR 614.1a). The effects run as the source's controller with the
    /// conniving creature remembered; connive inside them is the creature's
    /// own connive, which this replacement cannot apply to again (CR 614.5).
    ConniveInstead {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        predicate: CardPredicate,
        effects: Vec<Effect>,
    },
    /// "As this creature transforms into [this face], ..." (CR 614.1c): part
    /// of the transform of a permanent already on the battlefield, read from
    /// the face it turns to. Nothing uses the stack, and a permanent entering
    /// transformed has not transformed (CR 712.11a).
    AsTransforms(TransformAction),
    /// Life gained becomes `gained * multiplier + additional` (CR 614.1a).
    ModifyLifeGain {
        who: super::ability::Actor,
        #[author(default = 1)]
        #[serde(skip_serializing_if = "is_one_multiplier")]
        multiplier: i32,
        additional: i32,
    },
    /// Cards milled become `milled * multiplier + additional` (CR 614.1a).
    ModifyMill {
        who: super::ability::Actor,
        #[author(default = 1)]
        #[serde(skip_serializing_if = "is_one_multiplier")]
        multiplier: i32,
        additional: i32,
    },
    /// "If [who] would draw one or more cards, they draw that many plus
    /// `additional` instead". It replaces the whole instruction before any
    /// card moves, not each draw (CR 121.2a, 616.1g).
    ModifyDraw {
        who: super::ability::Actor,
        additional: usize,
    },
    /// "[who] skips [what]" (CR 614.1b, 614.10). Printed, `who` is read
    /// against the source's controller; as a record on a player, against that
    /// player. An extra turn stays queued until it would begin.
    Skip {
        who: super::ability::Actor,
        what: Skipped,
    },
    /// Matching permanents enter the battlefield untapped (CR 614.1d).
    EntersUntapped {
        on: EntryScope,
    },
    ModifyDamage {
        source: DamageSource,
        recipient: DamageRecipient,
        #[author(default)]
        #[serde(default, skip_serializing_if = "crate::ability::DamageKind::is_any")]
        kind: crate::ability::DamageKind,
        transform: DamageTransform,
    },
    /// Matching permanents enter the battlefield tapped (CR 614.1c, 614.1d): `on`
    /// names this object (own entry) or a scope a battlefield source applies
    /// (CR 614.12).
    EntersTapped {
        on: EntryScope,
    },
    /// "Instead it enters tapped and attacking" (CR 614.1c, 508.4, 506.3): a
    /// matching creature entering during its controller's combat enters
    /// tapped, attacking a defender that controller chooses. It was never
    /// declared as an attacker, so "attacks" abilities don't trigger.
    EntersAttacking {
        on: EntryScope,
    },
    /// This object enters tapped unless its entering controller meets the
    /// stated exception (CR 614.1c, 614.12).
    EntersTappedUnless(EntryUnless),
    /// Riot (CR 702.136a): as a matching permanent enters, its controller
    /// chooses a +1/+1 counter or haste. Every instance asks separately
    /// (CR 702.136b), and haste lasts indefinitely.
    Riot {
        on: EntryScope,
    },
    EntersWithCounters {
        on: EntryScope,
        kind: CounterKind,
        count: EffectValue,
        /// Set the entering tap state as part of this same replacement,
        /// independently of later changes to the counters.
        #[serde(skip_serializing_if = "Option::is_none")]
        tapped_if: Option<Box<Condition>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        condition: Option<Condition>,
    },
    /// While this permanent is on the battlefield, unspent mana its
    /// controller would lose as a step or phase ends becomes red instead
    /// (CR 106.4, 614.1a). Read by `Game::clear_mana_pools`.
    UnspentManaBecomesRed,
    /// Replace a positive placement on a matching permanent with
    /// `count * multiplier + additional` counters. Entry counters are placements
    /// too (CR 122.6). `None` matches every counter kind.
    ModifyCounters {
        /// Who controls the permanent receiving the counters, relative to the source.
        #[author(default = Actor::You)]
        #[serde(skip_serializing_if = "Actor::is_you")]
        controlled_by: Actor,
        /// Only placements caused by effects, including replacement effects
        /// applied to an original cost or turn action (CR 614.16).
        effects_only: bool,
        kind: Option<CounterKind>,
        predicate: CardPredicate,
        multiplier: i32,
        additional: i32,
        /// Who must be putting the counters, relative to this effect's
        /// controller ("if you would put counters"). Entry counters are put by
        /// the entering permanent's controller (CR 122.6).
        #[serde(default, skip_serializing_if = "Actor::is_any")]
        who: Actor,
    },
    /// "If [who] tap a [predicate] for mana, it produces `multiplier` times as
    /// much of that mana instead" (CR 614.1, Nyxbloom Ancient). Every matching
    /// replacement multiplies the tapped permanent's own production before
    /// triggered mana abilities add their bonuses (CR 106.12a).
    MultiplyTappedMana {
        who: Actor,
        predicate: CardPredicate,
        multiplier: u8,
    },
    /// Replace a logical creation under your control, before any token enters
    /// (CR 616.1g). Entry and copy terms belong to every resulting token.
    MultiplyTokens {
        /// Whose tokens: "under your control" (default) or any player's.
        #[author(default = Actor::You)]
        #[serde(skip_serializing_if = "Actor::is_you")]
        controlled_by: Actor,
        multiplier: i32,
    },
    /// "If one or more tokens that are creatures would be created under your
    /// control, those tokens plus `count` `token` are created instead"
    /// (CR 614.1a); the addition is created once, however many were.
    AddTokens {
        predicate: CardPredicate,
        #[serde(rename = "token_name")]
        token: String,
        count: i32,
    },
    /// "If one or more tokens matching `predicate` would be created under your
    /// control, that many [`with`] are created instead" (CR 614.1a).
    ReplaceTokenCreation {
        predicate: CardPredicate,
        with: TokenReplacement,
        /// "You may": the creating player can decline it, which spends this
        /// replacement for the event (CR 614.5).
        #[author(default = false)]
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        optional: bool,
    },
    /// Apply a copy before other entry replacements (CR 614.12, 616.1c).
    /// `exceptions` become part
    /// of the copiable values ("except it has this card's other abilities",
    /// CR 707.9b). It leaves the battlefield as its printed card.
    EntersAsCopy {
        on: EntryCopyScope,
        /// "Enter tapped as a copy" (CR 614.1c): only taking the copy taps.
        #[author(default = false)]
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        tapped: bool,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        exceptions: Vec<crate::effect::CopyException>,
        /// CR 707.9e: these counters belong to this entry instruction.
        #[serde(skip_serializing_if = "Option::is_none")]
        additional_counters: Option<(CounterKind, EffectValue)>,
        /// "...enters with additional counters on it equal to the same number
        /// and kinds of counters the copied permanent has" (CR 707.9e, 122.6).
        #[author(default = false)]
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        copied_counters: bool,
        /// "When you do": a reflexive trigger of the entering permanent
        /// (CR 603.12) whose context is the chosen graveyard card.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        then: Vec<Effect>,
    },
    /// A regeneration shield (CR 701.19a): the next time this permanent would
    /// be destroyed, instead remove all damage from it, tap it and remove it
    /// from combat. Applying it spends the record that holds it.
    Regenerate,
    /// A shield counter against an effect's destruction (CR 122.1c): instead
    /// remove one from this permanent.
    ShieldDestruction,
    /// "If [another] [matching] creature [whose] would be destroyed, instead
    /// remove all [kind] counters from it and all damage dealt to it is
    /// healed" (CR 614.1a, 701.8a, 120.6). Unlike regeneration it neither
    /// taps nor removes from combat.
    DestroyInstead {
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        predicate: Box<CardPredicate>,
        /// "Another": not the permanent that has this replacement.
        #[author(default = false)]
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        another: bool,
        remove: CounterKind,
    },
}

/// An instruction a mana ability may carry beyond its output without
/// becoming a stack ability (CR 605.1a): untargeted life changes, and
/// counters on the source itself (Foreboding Statue's omen counter).
/// What a mana ability may do after adding its mana. None of these moves a
/// card to or from a library, so an activation that would (draw, mill,
/// search, put into a library) uses the stack (CR 605.1a).
fn is_mana_suffix_effect(effect: &Effect) -> bool {
    let allowed_suffix = match effect {
        Effect::DealDamage {
            what: ObjectSelector::Players(who),
            ..
        } => !matches!(
            who,
            PlayerSelector::Target(_) | PlayerSelector::TargetClause(_)
        ),
        Effect::GainLife { .. }
        | Effect::DrainLife { .. }
        | Effect::LoseLife { .. }
        | Effect::CreateDelayedTrigger { .. }
        // CR 603.12: the reflexive ability uses the stack on its own.
        | Effect::WhenYouDo { .. }
        | Effect::PutCounters {
            on: ObjectSelector::This,
            ..
        } => true,
        _ => effect.reads_produced_color(),
    };
    allowed_suffix && !effect.reads_target()
}

#[test]
fn only_untargeted_player_damage_can_follow_mana_output() {
    let mana = Effect::add_mana(Mana::parse("R"));
    for (recipient, expected) in [
        (ObjectSelector::you(), true),
        (ObjectSelector::target(TargetSpec::player()), false),
        (
            ObjectSelector::Players(PlayerSelector::target(TargetSpec::player())),
            false,
        ),
        (
            ObjectSelector::Players(PlayerSelector::TargetClause(0)),
            false,
        ),
        (ObjectSelector::each(ObjectClause::creature()), false),
    ] {
        let ability = ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![mana.clone(), Effect::deal_damage(1, recipient)],
            ..Default::default()
        };
        assert_eq!(ability.pays_inline(), expected);
        assert_eq!(
            ability.is_mana_ability(),
            !ability.has_target_requirements()
        );
    }
}

#[test]
fn mana_ability_follows_cr_605_1a_not_what_the_payment_engine_runs() {
    use crate::ability::{
        DelayedEvent, DelayedExpiry, DelayedFrequency, TriggerCondition, TurnStep,
    };
    let mana = Effect::add_mana(Mana::parse("G"));
    let with = |costs: Vec<PaymentCost>, effects: Vec<Effect>| ActivatedAbilityDefinition {
        costs,
        effects,
        ..Default::default()
    };
    let tap = || vec![PaymentCost::source(How::Tapped)];

    // Outside what the payment engine runs, still a mana ability.
    let discard = with(
        vec![PaymentCost::source(How::Tapped), PaymentCost::Discard],
        vec![mana.clone()],
    );
    assert!(discard.is_mana_ability() && !discard.pays_inline());
    // Mana added by a nested instruction counts.
    let nested = with(
        tap(),
        vec![Effect::ForEachTarget {
            effects: vec![mana.clone()],
        }],
    );
    assert!(nested.is_mana_ability());

    let loyalty = with(
        vec![PaymentCost::Loyalty(LoyaltyCost::Fixed(1))],
        vec![mana.clone()],
    );
    let targeted = with(
        tap(),
        vec![
            mana.clone(),
            Effect::deal_damage(1, ObjectSelector::target(TargetSpec::player())),
        ],
    );
    let no_mana = with(
        tap(),
        vec![Effect::GainLife {
            who: PlayerSelector::You,
            amount: EffectValue::Fixed(1),
        }],
    );
    let delayed = with(
        tap(),
        vec![Effect::CreateDelayedTrigger {
            intervening_if: None,
            event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::Upkeep,
                Actor::AnyPlayer,
            ))),
            frequency: DelayedFrequency::Once,
            expiry: DelayedExpiry::Never,
            remember: None,
            x: None,
            program: vec![mana.clone()].into(),
        }],
    );
    let draws = with(
        tap(),
        vec![mana.clone(), Effect::draw_cards(EffectValue::Fixed(1))],
    );
    let nested_mill = with(
        tap(),
        vec![
            mana.clone(),
            Effect::ForEachTarget {
                effects: vec![Effect::mill(1)],
            },
        ],
    );
    let library_cost = with(
        vec![PaymentCost::Exile {
            what: ObjectSelector::Zone(ZoneType::Library),
        }],
        vec![mana],
    );
    for ability in [
        loyalty,
        targeted,
        no_mana,
        delayed,
        draws,
        nested_mill,
        library_cost,
    ] {
        assert!(!ability.is_mana_ability(), "{ability:?}");
    }
}

/// Materialize `Effect::AddOneColorManaValue` once its count is known. Shared
/// by layer evaluation (for `EffectValue::Fixed`) and dynamic/resolution reads.
pub fn materialize_one_color_mana(
    amount: i32,
    chosen_color: bool,
    creature_purposes: &[crate::mana::CreatureManaPurpose],
    restriction: Option<&crate::mana::ManaRestriction>,
    chosen: Option<&crate::permanent::ValueChoice>,
) -> Effect {
    use crate::{
        mana::{ManaRestriction, SpendPredicate},
        permanent::ValueChoice,
    };
    let amount = amount.max(0) as usize;
    if amount == 0 {
        return Effect::add_mana(Mana::default());
    }
    let chosen_type = (!creature_purposes.is_empty()).then(|| {
        let mut purposes = BTreeSet::new();
        if let Some(ValueChoice::CreatureType(t)) = chosen {
            let creature_of_type = || CardPredicate {
                card_type: Some(CardType::Creature),
                ..CardPredicate::subtype(t)
            };
            for p in creature_purposes {
                purposes.insert(match p {
                    crate::mana::CreatureManaPurpose::Cast => {
                        SpendPredicate::Spell(creature_of_type())
                    }
                    crate::mana::CreatureManaPurpose::Activate => {
                        SpendPredicate::activated(creature_of_type())
                    }
                    crate::mana::CreatureManaPurpose::CastSpell => {
                        SpendPredicate::Spell(CardPredicate::subtype(t))
                    }
                    crate::mana::CreatureManaPurpose::ActivateSource => {
                        SpendPredicate::activated(CardPredicate::subtype(t))
                    }
                });
            }
        }
        ManaRestriction::only_predicates(purposes)
    });
    let restriction = chosen_type.or_else(|| restriction.cloned());
    let output = |color: Color| {
        let mut amounts = [0; 6];
        amounts[color as usize] = amount.min(u8::MAX as usize) as u8;
        match &restriction {
            Some(r) => Mana::restricted_to(r.clone(), amounts),
            None => Mana {
                mana: amounts,
                ..Default::default()
            },
        }
    };
    if chosen_color {
        Effect::add_mana(match chosen {
            Some(ValueChoice::Color(c)) => output(*c),
            _ => Mana::default(),
        })
    } else {
        Effect::mana_choice(Color::COLORS.map(output))
    }
}

/// Materialize `Effect::AddManaCombination` once X is known: one mode per
/// multiset of `colors` of size X (CR 106.1), in non-decreasing color order
/// so `{U}{R}` and `{R}{U}` are one choice. Negative X adds nothing.
pub fn materialize_mana_combination(
    amount: i32,
    colors: &crate::mana::Colors,
    restriction: Option<&crate::mana::ManaRestriction>,
) -> Effect {
    let amount = amount.clamp(0, u8::MAX as i32) as u8;
    let colors: Vec<Color> = colors.iter().copied().collect();
    if amount == 0 || colors.is_empty() {
        return Effect::add_mana(Mana::default());
    }
    let mut outputs = Vec::new();
    let mut amounts = [0u8; 6];
    fn split(
        colors: &[Color],
        remaining: u8,
        amounts: &mut [u8; 6],
        outputs: &mut Vec<Mana>,
        restriction: Option<&crate::mana::ManaRestriction>,
    ) {
        let [color, rest @ ..] = colors else {
            return;
        };
        if rest.is_empty() {
            amounts[*color as usize] = remaining;
            outputs.push(match restriction {
                Some(r) => Mana::restricted_to(r.clone(), *amounts),
                None => Mana {
                    mana: *amounts,
                    ..Default::default()
                },
            });
            amounts[*color as usize] = 0;
            return;
        }
        for count in (0..=remaining).rev() {
            amounts[*color as usize] = count;
            split(rest, remaining - count, amounts, outputs, restriction);
        }
        amounts[*color as usize] = 0;
    }
    split(&colors, amount, &mut amounts, &mut outputs, restriction);
    match <[Mana; 1]>::try_from(outputs) {
        Ok([only]) => Effect::add_mana(only),
        Err(outputs) => Effect::mana_choice(outputs),
    }
}

/// A single fixed immediate mana output (CR 605.1a).
fn fixed_mana_output(effect: &Effect) -> Option<&Mana> {
    match effect {
        Effect::AddMana {
            mana,
            amount: EffectValue::Fixed(1),
            until_end_of_combat: false,
        } => Some(mana),
        _ => None,
    }
}

/// The concrete choices of one finalized leading mana effect.
pub fn mana_output_choices(effect: &Effect) -> Option<Vec<Mana>> {
    if let Some(mana) = fixed_mana_output(effect) {
        return Some(vec![mana.clone()]);
    }
    match effect {
        Effect::ChooseOne { options } => options
            .iter()
            .map(|effects| match effects.as_slice() {
                [effect] => fixed_mana_output(effect).cloned(),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Whether `effect` has concrete fixed mana outputs (`mana_choices` is `Some`).
fn is_static_mana_output(effect: &Effect) -> bool {
    fixed_mana_output(effect).is_some()
        || matches!(
            effect,
            Effect::ChooseOne { options }
                if options
                    .iter()
                    .all(|effects| matches!(effects.as_slice(), [e] if fixed_mana_output(e).is_some()))
        )
}

impl Effect {
    /// "This creature becomes that color": a mana ability's instruction that
    /// refers to the mana it added, so it follows the color choice
    /// (CR 608.2c, 605.3b) rather than preceding it.
    pub fn reads_produced_color(&self) -> bool {
        matches!(
            self,
            Effect::ApplyContinuous {
                affected: ObjectSelector::This,
                modification: crate::effect::Modification::SetChosenColor,
                ..
            }
        )
    }
}

/// Whether `effect` only adds mana now (CR 605.1a), perhaps after a choice or
/// a condition, in a quantity or colors that may depend on the board.
pub fn is_mana_output(effect: &Effect) -> bool {
    match effect {
        Effect::AddMana {
            until_end_of_combat,
            ..
        } => !until_end_of_combat,
        Effect::AddOneColorManaValue { .. }
        | Effect::AddManaCombination { .. }
        | Effect::AddManaPerColor { .. }
        | Effect::AddManaOfType { .. } => true,
        Effect::If {
            then, otherwise, ..
        } => [then, otherwise]
            .iter()
            .all(|branch| matches!(branch.as_slice(), [effect] if is_mana_output(effect))),
        Effect::ChooseOne { options } => options.iter().all(|option| {
            matches!(option.as_slice(), [effect @ Effect::AddMana { .. }] if is_mana_output(effect))
        }),
        _ => false,
    }
}

impl ActivatedAbilityDefinition {
    /// Whether this is an ability of the given keyword kind.
    pub fn is_kind(&self, kind: ActivatedKind) -> bool {
        match kind {
            ActivatedKind::Equip => self.equip,
            ActivatedKind::PowerUp => self.restrictions.power_up,
            ActivatedKind::Exhaust => self.restrictions.exhaust,
        }
    }

    /// Crew (CR 702.122a). Tap creatures to turn this Vehicle into a creature.
    pub fn crew(power: i32) -> Self {
        Self {
            costs: vec![PaymentCost::crew(power)],
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                crate::effect::Modification::BecomeCreature,
            )],
            ..Default::default()
        }
    }

    /// Saddle (CR 702.171a). Tap creatures to make this Mount saddled.
    pub fn saddle(power: i32) -> Self {
        Self {
            costs: vec![PaymentCost::saddle(power)],
            restrictions: ActivationRestrictions::sorcery(),
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                crate::effect::Modification::Saddled,
            )],
            ..Default::default()
        }
    }

    /// Embalm (CR 702.128a). Exile this card from your graveyard to create a
    /// white Zombie token copy of it with no mana cost.
    pub fn embalm(mana_cost: ManaCost) -> Self {
        use crate::effect::CopyException;
        Self {
            zone: ActivationZone::Graveyard,
            mana_cost,
            costs: vec![PaymentCost::source(How::Exiled)],
            restrictions: ActivationRestrictions::sorcery(),
            effects: vec![Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::Paid(How::Exiled),
                exceptions: vec![
                    CopyException::SetColors([Color::White].into_iter().collect()),
                    CopyException::AddSubtypes(vec!["Zombie".into()]),
                    CopyException::NoManaCost,
                ],
                tapped: false,
                tapped_and_attacking: false,
            }],
            ..Default::default()
        }
    }

    /// Cycling (CR 702.29a). Discard this card to draw a card.
    pub fn cycling(mana_cost: ManaCost) -> Self {
        Self::discard_from_hand(mana_cost, vec![Effect::draw_cards(1.into())])
    }

    /// Typecycling (CR 702.29e). Discard this card to search for a matching card.
    pub fn typecycling(mana_cost: ManaCost, predicate: CardPredicate) -> Self {
        Self::discard_from_hand(
            mana_cost,
            vec![Effect::search_library(
                predicate,
                1.into(),
                vec![Effect::return_to_hand(ObjectSelector::Selected)],
            )],
        )
    }

    fn discard_from_hand(mana_cost: ManaCost, effects: Vec<Effect>) -> Self {
        Self {
            zone: ActivationZone::Hand,
            costs: vec![PaymentCost::source(How::Discarded)],
            cycling: true,
            mana_cost,
            effects,
            ..Default::default()
        }
    }

    pub fn loyalty(cost: i16, effects: Vec<Effect>) -> Self {
        Self {
            costs: vec![PaymentCost::Loyalty(LoyaltyCost::Fixed(cost))],
            effects,
            ..Default::default()
        }
    }

    pub fn announces_x(&self) -> bool {
        self.mana_cost.x > 0
            || self.loyalty_cost() == Some(LoyaltyCost::MinusX)
            || self.remove_counters_x().is_some()
            || self.has_counted_cost_x()
    }

    /// Whether a non-mana cost counts the announced X (`SacrificeX`, `TapX`,
    /// `ExileFromGraveyardX`, "Pay X life").
    pub fn has_counted_cost_x(&self) -> bool {
        self.costs.iter().any(|cost| {
            matches!(
                cost,
                PaymentCost::SacrificeX(_)
                    | PaymentCost::SacrificeManaValueX(_)
                    | PaymentCost::TapX(_)
                    | PaymentCost::ExileFromGraveyardX { .. }
                    | PaymentCost::DiscardX
            ) || matches!(cost, PaymentCost::LifeValue(value) if **value == EffectValue::X)
        })
    }

    /// Whether an announced X picks which mana value is sacrificed, so that a
    /// larger X can be payable where a smaller one is not.
    pub fn sacrifices_mana_value_x(&self) -> bool {
        self.costs
            .iter()
            .any(|cost| matches!(cost, PaymentCost::SacrificeManaValueX(_)))
    }

    /// The permanents an announced X may tap, if the ability taps X.
    pub fn tap_x(&self) -> Option<&TapCost> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::TapX(tap) => Some(tap),
            _ => None,
        })
    }

    /// The graveyard cards an announced X may exile, if the ability exiles X.
    pub fn exile_from_graveyard_x(&self) -> Option<&CardPredicate> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::ExileFromGraveyardX { predicate } => Some(predicate),
            _ => None,
        })
    }

    /// Whether an announced X is the number of cards discarded.
    pub fn discards_x(&self) -> bool {
        self.costs
            .iter()
            .any(|cost| matches!(cost, PaymentCost::DiscardX))
    }

    /// This ability once X is announced: each X-counted cost is the fixed
    /// cost of X objects (CR 107.1c). `None` when no cost counts X.
    pub fn with_announced_x(&self, x: i32) -> Option<Self> {
        if !self.has_counted_cost_x() {
            return None;
        }
        let count = u8::try_from(x).unwrap_or(u8::MAX);
        let mut announced = self.clone();
        // Tapping zero permanents or paying zero life is no cost at all.
        announced.costs.retain(|cost| {
            x > 0
                || !matches!(cost, PaymentCost::TapX(_))
                    && !matches!(cost, PaymentCost::LifeValue(value) if **value == EffectValue::X)
        });
        if let Some(at) = announced
            .costs
            .iter()
            .position(|cost| matches!(cost, PaymentCost::DiscardX))
        {
            announced.costs.splice(
                at..=at,
                std::iter::repeat_n(PaymentCost::Discard, usize::from(count)),
            );
        }
        for cost in &mut announced.costs {
            match cost {
                PaymentCost::SacrificeX(sacrifice) => {
                    let mut sacrifice = sacrifice.clone();
                    sacrifice.count = usize::from(count);
                    *cost = PaymentCost::Sacrifice(sacrifice);
                }
                PaymentCost::SacrificeManaValueX(sacrifice) => {
                    let mut sacrifice = sacrifice.clone();
                    sacrifice.predicate.min_mana_value = Some(count);
                    sacrifice.predicate.max_mana_value = Some(count);
                    *cost = PaymentCost::Sacrifice(sacrifice);
                }
                PaymentCost::TapX(tap) => {
                    let mut tap = tap.clone();
                    tap.count = usize::from(count);
                    *cost = PaymentCost::Tap(tap, crate::payment::Toward::Printed);
                }
                PaymentCost::ExileFromGraveyardX { predicate } => {
                    *cost = PaymentCost::ExileFromGraveyard {
                        predicate: predicate.clone(),
                        count,
                    };
                }
                PaymentCost::LifeValue(value) if **value == EffectValue::X => {
                    *cost = PaymentCost::Life(u32::try_from(x).unwrap_or(0));
                }
                _ => {}
            }
        }
        Some(announced)
    }

    /// The kind of counter the source removes in the announced number X.
    pub fn remove_counters_x(&self) -> Option<CounterKind> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::RemoveCountersX { kind } => Some(*kind),
            _ => None,
        })
    }

    /// Whether activating the ability spends one of its uses on the object.
    pub fn is_use_limited(&self) -> bool {
        self.restrictions.once_per_object()
            || self.restrictions.once_each_turn
            || self.loyalty_cost().is_some()
    }

    /// Equip attaches the Equipment to a creature its controller controls (CR 702.6).
    pub fn equip(mana_cost: ManaCost) -> Self {
        Self {
            equip: true,
            restrictions: ActivationRestrictions::sorcery(),
            mana_cost,
            effects: vec![Effect::attach(ObjectSelector::target(
                TargetSpec::creature_you_control(),
            ))],
            ..Default::default()
        }
    }

    /// Equip {cost}: the equip target must also match `predicate` (CR 702.6a).
    pub fn equip_matching(mana_cost: ManaCost, predicate: CardPredicate) -> Self {
        let target = TargetSpec::permanent_you_control(CardPredicate {
            card_type: Some(CardType::Creature),
            ..predicate
        });
        Self {
            equip: true,
            restrictions: ActivationRestrictions::sorcery(),
            mana_cost,
            effects: vec![Effect::attach(ObjectSelector::target(target))],
            ..Default::default()
        }
    }

    /// Output and later instructions of a mana activation supported by the
    /// payment engine. Each activation consumes a resource even if it adds
    /// no usable mana. A counter-only activation cannot replenish counters.
    /// The payment engine pays one unrestricted "exile N cards from your
    /// graveyard" cost by count, but not other graveyard-exile costs or a
    /// chosen tap together with a chosen sacrifice, so those activations go
    /// on the stack.
    pub fn mana_parts(&self) -> Option<(&Effect, &[Effect])> {
        let (output, suffix) = self.effects.split_first()?;
        if self.zone != ActivationZone::Battlefield
            || !is_mana_output(output)
            || self.waterbend
            || self.loyalty_cost().is_some()
            || self.tap_cost().is_some() && self.sacrifice().is_some()
            || self.has_graveyard_exile_cost() && self.mana_graveyard_exile().is_none()
            || self.pays_with(&ObjectSelector::This, How::Returned)
            || self.discards_source()
            || self.discards_card()
            || self.has_grantor_cost()
            || self.tap_power().is_some()
            || self.stations()
        {
            return None;
        }
        let finite = self.source_departure().is_some()
            || self.taps_source()
            || self.is_use_limited()
            || self.tap_cost().is_some_and(|cost| cost.count > 0)
            || self.sacrifice().is_some_and(|cost| cost.count > 0)
            || self.remove_counters().is_some_and(|(_, count)| count > 0)
                && self.add_counters().is_none();
        (finite && suffix.iter().all(is_mana_suffix_effect)).then_some((output, suffix))
    }

    /// Whether the activation must exile selected graveyard cards.
    pub fn has_graveyard_exile_cost(&self) -> bool {
        self.costs
            .iter()
            .any(|cost| matches!(cost, PaymentCost::ExileFromGraveyard { count, .. } if *count > 0))
    }

    /// The count of cards a mana ability exiles from its controller's
    /// graveyard: its only graveyard cost, with any card eligible.
    pub fn mana_graveyard_exile(&self) -> Option<u8> {
        let mut exiles = self.costs.iter().filter_map(|cost| match cost {
            PaymentCost::ExileFromGraveyard { predicate, count } if *count > 0 => {
                Some((predicate, *count))
            }
            _ => None,
        });
        let (predicate, count) = exiles.next()?;
        (exiles.next().is_none()
            && !self
                .costs
                .iter()
                .any(|cost| matches!(cost, PaymentCost::ExileFromGraveyardSymbols { .. }))
            && *predicate == CardPredicate::default())
        .then_some(count)
    }

    /// Whether the payment engine runs this activation inline, adding its
    /// mana without using the stack ([`Self::mana_parts`]).
    pub fn pays_inline(&self) -> bool {
        self.mana_parts().is_some()
    }

    /// CR 605.1a: not a loyalty ability, no target, could add mana as it
    /// resolves, and neither cost nor effect moves a card to or from a
    /// library. Rules that name mana abilities read this; what the payment
    /// engine can execute is [`Self::pays_inline`].
    pub fn is_mana_ability(&self) -> bool {
        self.loyalty_cost().is_none()
            && !self.has_target_requirements()
            && self.effects.iter().any(Effect::could_add_mana)
            && !self.costs.iter().any(PaymentCost::moves_library_card)
            && !self
                .effects
                .iter()
                .any(|effect| effect.moves_library_card(false))
    }

    /// A mana ability whose output reads the game ("Add {G} for each Elf you
    /// control", a conditional branch, X mana of one color). Characteristics
    /// finalize it to concrete [`Self::mana_choices`] when they are read.
    pub fn has_dynamic_mana_output(&self) -> bool {
        self.mana_parts()
            .is_some_and(|(output, _)| !is_static_mana_output(output))
    }

    /// Resolve a fixed-count `AddOneColorManaValue` mana ability from the
    /// permanent's entry choice during layer evaluation so it becomes a static
    /// output instead of requiring per-read finalization.
    pub fn resolve_fixed_entry_mana(&mut self, chosen: Option<&crate::permanent::ValueChoice>) {
        let Some((
            Effect::AddOneColorManaValue {
                amount: EffectValue::Fixed(amount),
                chosen_color,
                creature_purposes,
                restriction,
            },
            _,
        )) = self.mana_parts()
        else {
            return;
        };
        self.effects[0] = materialize_one_color_mana(
            *amount,
            *chosen_color,
            creature_purposes,
            restriction.as_ref(),
            chosen,
        );
    }

    /// The concrete outputs of a mana ability: a leading effect adding one of
    /// these mana. `None` for an ability that uses the stack and for a mana
    /// ability whose output has not been finalized against the game
    /// (`Game::characteristics` finalizes every dynamic output it returns).
    pub fn mana_choices(&self) -> Option<Vec<Mana>> {
        let (output, _) = self.mana_parts()?;
        mana_output_choices(output)
    }

    /// Tapping this permanent is the entire cost and producing mana its only effect.
    pub fn is_simple_mana_tap(&self) -> bool {
        self.pays_inline() && self.taps_source() && !self.mana_tap_needs_decision()
    }

    /// The fixed, unrestricted mana from a battlefield `{T}` activation with
    /// no other costs or effects, such as intrinsic mana under CR 305.6.
    pub fn plain_mana_tap(&self) -> Option<&Mana> {
        let [effect] = self.effects.as_slice() else {
            return None;
        };
        if !self.is_simple_mana_tap()
            || self.modal
            || !self.restrictions.is_none()
            || self.costs.len() != 1
            || !self.cost_modifications.is_empty()
        {
            return None;
        }
        fixed_mana_output(effect).filter(|mana| mana.classes().is_empty())
    }

    /// For a mana ability with {T}, an extra cost, limited use or side
    /// effect requires the player to choose the activation explicitly.
    pub fn mana_tap_needs_decision(&self) -> bool {
        self.mana_cost.mana_value != 0
            || self.mana_cost.x != 0
            || self.has_graveyard_exile_cost()
            || self.is_use_limited()
            || self.mana_activation_has_side_effects()
    }

    /// The total power of other creatures this ability taps as a cost, and
    /// the keyword that asks for it.
    pub fn tap_power(&self) -> Option<(i32, crate::payment::Toward)> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::TapPower { power, toward } => Some((*power, *toward)),
            _ => None,
        })
    }

    /// "Station" (CR 702.184a): the effects read the tapped creature's power
    /// from the activation's receipt (`EffectValue::StationAmount`).
    pub fn stations(&self) -> bool {
        self.chosen_tap()
            .is_some_and(|(_, toward)| toward == crate::payment::Toward::Station)
    }

    /// "Tap N untapped [predicate] you control", the printed chosen tap cost.
    pub fn tap_cost(&self) -> Option<&TapCost> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::Tap(tap, crate::payment::Toward::Printed) => Some(tap),
            _ => None,
        })
    }

    /// Counters removed from the source as a cost ("Remove a +1/+1 counter
    /// from this"), paid without a choice.
    pub fn remove_counters(&self) -> Option<(CounterKind, u16)> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::RemoveCounters {
                from: ObjectSelector::This,
                kind: Some(kind),
                count,
            } => Some((*kind, *count)),
            _ => None,
        })
    }

    /// Counters put on the source as a cost.
    pub fn add_counters(&self) -> Option<(CounterKind, u16)> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::AddCounters { kind, count } => Some((*kind, *count)),
            _ => None,
        })
    }

    /// "Sacrifice a [predicate]": chosen permanents.
    pub fn sacrifice(&self) -> Option<&SacrificeCost> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::Sacrifice(sacrifice) => Some(sacrifice),
            _ => None,
        })
    }

    /// "Pay N life" (CR 119.4); 0 without a life cost.
    pub fn life_cost(&self) -> u32 {
        self.costs.iter().map(PaymentCost::life).sum()
    }

    /// Whether `cost` is paid at its fixed place by `Game::cost_components`
    /// rather than in printed order with the other `costs`.
    pub fn pays_at_named_step(cost: &PaymentCost) -> bool {
        matches!(
            cost,
            PaymentCost::Discard
                | PaymentCost::DiscardMatching(_)
                | PaymentCost::Object { .. }
                | PaymentCost::Tap(..)
                | PaymentCost::TapPower { .. }
                | PaymentCost::AddCounters { .. }
                | PaymentCost::Sacrifice(_)
                | PaymentCost::Life(_)
                | PaymentCost::Loyalty(_)
                | PaymentCost::RemoveCountersX { .. }
                | PaymentCost::RemoveCounters {
                    from: ObjectSelector::This,
                    kind: Some(_),
                    ..
                }
        )
    }

    /// The permanents this ability taps as a chosen cost and the part of the
    /// cost they pay: its printed tap cost, or station's one creature. The
    /// station creature is another than the source, which the predicate
    /// cannot say; the payment's candidates exclude it.
    pub fn chosen_tap(&self) -> Option<(TapCost, crate::payment::Toward)> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::Tap(tap, toward) => Some((tap.clone(), *toward)),
            _ => None,
        })
    }

    /// Whether part of the cost is paid by the permanent that granted this
    /// ability (exiling or tapping it), which the activation then names.
    pub fn has_grantor_cost(&self) -> bool {
        self.costs.iter().any(|cost| {
            matches!(
                cost,
                PaymentCost::Object {
                    what: ObjectSelector::Grantor,
                    ..
                }
            )
        })
    }

    /// Whether a cost does `how` to the object `what` names.
    pub fn pays_with(&self, what: &ObjectSelector, how: How) -> bool {
        self.costs.iter().any(|cost| {
            matches!(cost, PaymentCost::Object { what: paid, how: done }
                if *done == how && paid == what)
        })
    }

    /// The {T} symbol (CR 107.5): tap this permanent, which must have been
    /// under its controller's control since their most recent turn began
    /// if it is a creature (CR 302.6).
    pub fn taps_source(&self) -> bool {
        self.pays_with(&ObjectSelector::This, How::Tapped)
    }

    /// A loyalty symbol in the activation cost (CR 606.2).
    pub fn loyalty_cost(&self) -> Option<LoyaltyCost> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::Loyalty(loyalty) => Some(*loyalty),
            _ => None,
        })
    }

    /// "Sacrifice this": the activation consumes its source.
    pub fn sacrifices_source(&self) -> bool {
        self.pays_with(&ObjectSelector::This, How::Sacrificed)
    }

    /// How paying the cost removes the source permanent from the battlefield
    /// (sacrificed, exiled, or returned to hand).
    pub fn source_departure(&self) -> Option<How> {
        self.costs.iter().find_map(|cost| match cost {
            PaymentCost::Object {
                what: ObjectSelector::This,
                how: how @ (How::Sacrificed | How::Exiled | How::Returned),
            } => Some(*how),
            _ => None,
        })
    }

    /// "Exile [the permanent granting this ability]".
    pub fn exiles_grantor(&self) -> bool {
        self.pays_with(&ObjectSelector::Grantor, How::Exiled)
    }

    /// "Tap [the permanent granting this ability]" (Fishing Pole); the
    /// grantor must be untapped.
    pub fn taps_grantor(&self) -> bool {
        self.pays_with(&ObjectSelector::Grantor, How::Tapped)
    }

    /// Discard this card (cycling, CR 702.29); only hand abilities do.
    pub fn discards_source(&self) -> bool {
        self.pays_with(&ObjectSelector::This, How::Discarded)
    }

    /// "Discard a card" or "discard your hand": cards from hand.
    pub fn discards_card(&self) -> bool {
        self.costs.iter().any(|cost| {
            matches!(
                cost,
                PaymentCost::Discard | PaymentCost::DiscardMatching(_) | PaymentCost::DiscardHand
            )
        })
    }

    /// Whether paying the cost removes the source permanent from the
    /// battlefield (sacrificed, exiled, or returned to hand).
    pub fn source_leaves(&self) -> bool {
        self.source_departure().is_some()
    }

    /// For a known mana ability, does activation change anything besides
    /// paying mana, tapping its own source and producing its output?
    pub fn mana_activation_has_side_effects(&self) -> bool {
        self.life_cost() > 0
            || self.remove_counters().is_some()
            || self.add_counters().is_some()
            || self.source_leaves()
            || self.sacrifice().is_some()
            || self.discards_source()
            || self.discards_card()
            || self.chosen_tap().is_some()
            || self.tap_power().is_some()
            || self.has_grantor_cost()
            || self.effects.len() > 1
    }

    /// What a mana ability does besides adding mana ("You gain 2 life"),
    /// resolving with it, off the stack, once per activation (CR 605.3b).
    /// Empty for an ability that is not a mana ability.
    pub fn mana_suffix(&self) -> &[Effect] {
        self.mana_parts().map_or(&[], |(_, suffix)| suffix)
    }

    /// The activation's targeting clauses (CR 602.2b, 601.2c), in order.
    pub fn target_requirements(&self) -> Cow<'_, [TargetRequirement]> {
        effect_target_requirements(&self.effects)
    }

    pub fn target_clauses(&self) -> TargetClauses<'_> {
        effect_target_clauses(&self.effects)
    }

    pub fn has_target_requirements(&self) -> bool {
        self.effects
            .iter()
            .any(|effect| effect.declared_target().is_some())
    }
}

fn is_battlefield(zone: &ActivationZone) -> bool {
    *zone == ActivationZone::Battlefield
}

/// Where an activated ability can be activated from (CR 113.6, 602.1).
/// Abilities of cards outside the battlefield function only from the zone
/// their text names, or where their cost (discarding this card) requires.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub enum ActivationZone {
    #[default]
    Battlefield,
    Hand,
    Graveyard,
    /// CR 113.6: an ability granted to a card that works only while it is exiled.
    Exile,
}

impl ActivationZone {
    pub fn zone(self) -> ZoneType {
        match self {
            Self::Battlefield => ZoneType::Battlefield,
            Self::Hand => ZoneType::Hand,
            Self::Graveyard => ZoneType::Graveyard,
            Self::Exile => ZoneType::Exile,
        }
    }
}

/// "Sacrifice `count` [predicate]" (CR 701.21a), paid with distinct
/// permanents.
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
pub struct SacrificeCost {
    #[author(default = 1)]
    #[serde(skip_serializing_if = "sacrifices_one")]
    pub count: usize,
    pub predicate: CardPredicate,
    pub another: bool,
    /// Only permanents attached to the cost's source (CR 301.5c).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub attached_to_source: bool,
}

fn sacrifices_one(count: &usize) -> bool {
    *count == 1
}

/// A Layer-6 acquisition (CR 607.5) and its source if granted by an attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct AbilityGrant {
    pub key: crate::ability::GrantKey,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attachment: Option<AttachedGrant>,
}

/// The exact object whose `attached_grants().nth(index)` an ability granted to
/// another permanent came from; the stack keeps it after the grantor leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct AttachedGrant {
    #[serde(serialize_with = "crate::game_object::exact")]
    pub grantor: ObjectId,
    pub index: usize,
}

/// A chosen set of distinct untapped permanents, not a source {T} symbol.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    crate::walk::Walk,
)]
pub struct TapCost {
    pub predicate: CardPredicate,
    #[author(default = 1)]
    pub count: usize,
    /// "Another"/"other": the ability's own source can't be tapped for it
    /// (CR 602.2b).
    pub another: bool,
}

impl serde::Serialize for TapCost {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Preserve existing single-object definition digests and learning tokens.
        if self.count == 1 && !self.another {
            return self.predicate.serialize(serializer);
        }
        use serde::ser::SerializeStruct;
        let mut cost = serializer.serialize_struct("TapCost", 2 + usize::from(self.another))?;
        cost.serialize_field("predicate", &self.predicate)?;
        cost.serialize_field("count", &self.count)?;
        if self.another {
            cost.serialize_field("another", &true)?;
        }
        cost.end()
    }
}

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
pub enum LoyaltyCost {
    Fixed(i16),
    MinusX,
}

impl LoyaltyCost {
    pub fn counter_change(self, x: i32) -> i32 {
        match self {
            Self::Fixed(n) => i32::from(n),
            Self::MinusX => -x,
        }
    }
}

impl std::fmt::Display for LoyaltyCost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::MinusX => write!(f, "[−X]"),
            Self::Fixed(0) => write!(f, "[0]"),
            Self::Fixed(n) if n < 0 => write!(f, "[−{}]", n.unsigned_abs()),
            Self::Fixed(n) => write!(f, "[+{n}]"),
        }
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub struct ActivatedAbilityDefinition {
    /// Activation costs paid together with the mana cost below (CR 602.2b),
    /// {T} and loyalty symbols included. Each kind appears at most once;
    /// read them through the named accessors ([`Self::taps_source`],
    /// [`Self::loyalty_cost`], [`Self::pays_with`], [`Self::life_cost`],
    /// [`Self::sacrifice`], [`Self::chosen_tap`], ...), which also fix the
    /// order `Game::cost_components` pays them in.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub costs: Vec<PaymentCost>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cost_modifications: Vec<CostModification>,
    /// Omitted for battlefield abilities so existing definition digests hold.
    #[serde(skip_serializing_if = "is_battlefield")]
    pub zone: ActivationZone,
    /// This activation is cycling or a typecycling variant (CR 702.29).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cycling: bool,
    /// This activation is a ninjutsu ability (CR 702.49a): it returns an
    /// unblocked attacker you control and puts its source onto the battlefield
    /// attacking the same defender.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ninjutsu: bool,
    /// This activation is an equip ability (CR 702.6a), which effects such as
    /// "equip abilities you activate cost less" read. Other abilities that
    /// attach their source are not.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub equip: bool,
    /// This row is one bullet of a modal activated ability (CR 700.2a): its
    /// mode is chosen by announcing it (CR 602.2b), so activating it faces a
    /// dilemma (CR 700.17). The sibling rows share its costs.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub modal: bool,
    pub mana_cost: ManaCost,
    /// Waterbend cost (CR-style alternative payment): the generic part of
    /// `mana_cost` may be paid by tapping untapped artifacts/creatures the
    /// activating player controls, {1} per permanent tapped. Taps count as
    /// cost payment rather than a mana ability (CR 701.67).
    pub waterbend: bool,
    /// The least X the activation may announce ("X can't be 0", CR 107.3).
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub x_min: u8,
    /// "This ability can't be copied." It stays a legal target; an effect
    /// copying it makes nothing (CR 101.2).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cant_be_copied: bool,
    /// When and how often the ability may be activated (CR 602.5).
    #[serde(skip_serializing_if = "ActivationRestrictions::is_none")]
    pub restrictions: ActivationRestrictions,
    /// Resolution effects in printed order ("draw a card, then discard a card").
    pub effects: Vec<Effect>,
}

/// An activated ability as an object has it now, with the identity layer
/// evaluation gave it (CR 607.5). Reads as its authored definition. It has no
/// `Serialize` or `Walk`: runtime identity is written only where a live
/// announcement is serialized.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EffectiveActivation {
    /// The Layer-6 acquiring effect that granted or inherited the ability, or
    /// `None` for printed and Layer-1 copied abilities.
    pub acquired: Option<AbilityGrant>,
    /// The set the ability was printed in or acquired with, kept by "except
    /// it has this ability" so that the retained ability alone stays linked
    /// to what it exiled before the copy. `None` reads the set of the object
    /// that has the ability.
    pub linked_set: Option<crate::ability::AbilitySet>,
    /// Slot within the printed or acquired ability set, so the ability keeps
    /// its [`crate::ability::AbilityKey`] when earlier abilities come or go.
    /// Not the position in an effective ability list.
    pub slot: usize,
    pub ability: ActivatedAbilityDefinition,
}

impl EffectiveActivation {
    /// A printed or copied ability at `slot` of its object's printed set.
    pub fn printed(slot: usize, ability: ActivatedAbilityDefinition) -> Self {
        Self {
            slot,
            ability,
            ..Self::default()
        }
    }

    /// [`ActivatedAbilityDefinition::with_announced_x`], keeping the identity.
    pub fn with_announced_x(&self, x: i32) -> Option<Self> {
        Some(Self {
            ability: self.ability.with_announced_x(x)?,
            ..*self
        })
    }
}

impl std::ops::Deref for EffectiveActivation {
    type Target = ActivatedAbilityDefinition;

    fn deref(&self) -> &Self::Target {
        &self.ability
    }
}

impl std::ops::DerefMut for EffectiveActivation {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.ability
    }
}

/// "Activate only ..." restrictions on an activated ability (CR 602.5b,
/// 602.5d): when it may be activated and how often each object may use it.
/// Legality is checked as the ability is offered and activated, never again
/// on resolution.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub struct ActivationRestrictions {
    /// "Activate only as a sorcery" (CR 602.5d).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sorcery_timing: bool,
    /// "Activate only during your turn."
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub own_turn_only: bool,
    /// "Activate only ... before attackers are declared": before the turn's
    /// declare attackers step.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub before_attackers: bool,
    /// "Activate only if [condition]", asked of the activating player.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<Box<Condition>>,
    /// "Activate only once": each object may activate this ability only
    /// once (CR 602.5b, CR 400.7).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub once_only: bool,
    /// "Activate only once each turn" (CR 602.5b); counted per object.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub once_each_turn: bool,
    /// Exhaust: each object may activate this ability only once (CR 702.177a).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub exhaust: bool,
    /// Power-up: "costs less if this permanent entered this turn"; each
    /// object may activate it only once.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub power_up: bool,
}

impl ActivationRestrictions {
    /// "Activate only as a sorcery."
    pub fn sorcery() -> Self {
        Self {
            sorcery_timing: true,
            ..Self::default()
        }
    }

    /// "Activate only once each turn."
    pub fn once_each_turn() -> Self {
        Self {
            once_each_turn: true,
            ..Self::default()
        }
    }

    /// No restriction: the ability may be activated whenever its controller
    /// has priority and can pay.
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }

    /// Each object may activate this ability only once (exhaust, power-up
    /// or "activate only once").
    pub fn once_per_object(&self) -> bool {
        self.once_only || self.exhaust || self.power_up
    }
}

/// One static effect: once its first part applies, later layers retain its
/// affected objects even if its generating ability disappears (CR 613.6).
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
pub struct StaticContinuous {
    pub scope: StaticScope,
    pub condition: Option<Condition>,
    pub characteristic_defining: bool,
    pub modifications: Vec<crate::effect::Modification<EffectValue>>,
}

/// A source quality's learning-token leaf. Subtypes serialize as strings in the
/// catalog, like every printed subtype; the other qualities are enum variants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QualityLeaf {
    Variant(String),
    Text(&'static str),
}

/// The quality named by protection or "hexproof from" (CR 702.11, 702.16).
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
pub enum SourceQuality {
    Everything,
    Color(Color),
    CardType(CardType),
    ChosenColor,
    /// A subtype, by its table name ("protection from Vampires", CR 702.16a).
    Subtype(&'static str),
    /// "From each of your opponents" (CR 702.16k): any source controlled by
    /// a player other than the protected permanent's controller.
    Opponents,
    /// "Hexproof from monocolored": a source of exactly one color (CR 105.2a).
    Monocolored,
}

impl SourceQuality {
    /// Every standard source quality named by protection or hexproof-from.
    pub const ALL: &'static [Self] = &[
        Self::Everything,
        Self::Monocolored,
        Self::Color(Color::White),
        Self::Color(Color::Blue),
        Self::Color(Color::Black),
        Self::Color(Color::Red),
        Self::Color(Color::Green),
        Self::CardType(CardType::Artifact),
        Self::CardType(CardType::Battle),
        Self::CardType(CardType::Creature),
        Self::CardType(CardType::Enchantment),
        Self::CardType(CardType::Instant),
        Self::CardType(CardType::Kindred),
        Self::CardType(CardType::Land),
        Self::CardType(CardType::Planeswalker),
        Self::CardType(CardType::Sorcery),
    ];

    /// Plain domain name exposed on wire, Python, and Academy surfaces.
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::Everything => "everything",
            Self::ChosenColor => "chosen color",
            Self::Opponents => "your opponents",
            Self::Monocolored => "monocolored",
            Self::Color(Color::White) => "white",
            Self::Color(Color::Blue) => "blue",
            Self::Color(Color::Black) => "black",
            Self::Color(Color::Red) => "red",
            Self::Color(Color::Green) => "green",
            Self::Color(Color::Colorless) => "colorless",
            Self::Color(Color::Generic) => "generic",
            Self::CardType(CardType::Artifact) => "artifact",
            Self::CardType(CardType::Battle) => "battle",
            Self::CardType(CardType::Creature) => "creature",
            Self::CardType(CardType::Enchantment) => "enchantment",
            Self::CardType(CardType::Instant) => "instant",
            Self::CardType(CardType::Kindred) => "kindred",
            Self::CardType(CardType::Land) => "land",
            Self::CardType(CardType::Planeswalker) => "planeswalker",
            Self::CardType(CardType::Sorcery) => "sorcery",
            Self::Subtype(subtype) => subtype,
        }
    }

    /// "protection from Vampires": the subtype as the table spells it.
    pub fn subtype(name: &str) -> Self {
        Self::Subtype(
            crate::subtype::canonical_subtype(name)
                .unwrap_or_else(|| panic!("unclassified subtype {name:?}")),
        )
    }

    pub fn from_wire_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|quality| quality.wire_name() == name)
            .or_else(|| match name {
                "colorless" => Some(Self::Color(Color::Colorless)),
                "generic" => Some(Self::Color(Color::Generic)),
                "your opponents" => Some(Self::Opponents),
                _ => crate::subtype::canonical_subtype(name).map(Self::Subtype),
            })
    }

    /// The leaf of this quality's learning-token representation, with its kind.
    pub fn token_leaf(self) -> QualityLeaf {
        match self {
            Self::Everything => QualityLeaf::Variant("SourceQuality::Everything".into()),
            Self::ChosenColor => QualityLeaf::Variant("SourceQuality::ChosenColor".into()),
            Self::Opponents => QualityLeaf::Variant("SourceQuality::Opponents".into()),
            Self::Monocolored => QualityLeaf::Variant("SourceQuality::Monocolored".into()),
            Self::Color(color) => QualityLeaf::Variant(format!("Color::{color:?}")),
            Self::CardType(kind) => QualityLeaf::Variant(format!("CardType::{kind:?}")),
            Self::Subtype(subtype) => QualityLeaf::Text(subtype),
        }
    }

    /// Bind a linked entry choice before using this quality in a game query.
    pub fn with_entry_choice(self, choice: Option<&crate::permanent::ValueChoice>) -> Option<Self> {
        match (self, choice) {
            (Self::ChosenColor, Some(crate::permanent::ValueChoice::Color(color))) => {
                Some(Self::Color(*color))
            }
            (Self::ChosenColor, _) => None,
            (quality, _) => Some(quality),
        }
    }
}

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
pub enum CreatureRule {
    AttacksDespiteDefender,
    AssignDamageWithToughnessWhenGreater,
    AssignDamageWithAbsolutePower,
    StationWithToughnessWhenGreater,
    /// "Saddles Mounts and crews Vehicles using its toughness rather than its power."
    CrewSaddleWithToughness,
    /// "Saddles Mounts and crews Vehicles as though its power were N greater."
    /// Instances stack.
    CrewSaddlePowerBonus(i32),
}

/// Which triggered abilities trigger an additional time (CR 603.2d), with
/// an optional condition such as "as long as you have an enduring story".
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    crate::walk::Walk,
)]
pub struct AdditionalTriggers {
    pub scope: StaticScope,
    pub condition: Option<crate::ability::Condition>,
    /// Only triggers caused by this event count; `None` covers every cause.
    pub on: Option<AdditionalTriggerEvent>,
    /// Also covers the triggered abilities of the grantor controller's own
    /// emblems, which are not permanents the scope can match (CR 603.2d).
    pub include_own_emblems: bool,
}

/// The event whose causing of a trigger makes it trigger an additional time.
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
pub enum AdditionalTriggerEvent {
    /// "If a creature dying causes a triggered ability ... to trigger".
    CreatureDies,
    /// "If a land or Bird you control entering causes a triggered ability ...
    /// to trigger": the permanent entering is covered by this scope, read
    /// relative to the static's source.
    Enters(Box<StaticScope>),
    /// "If a creature attacking causes a triggered ability ... to trigger":
    /// the attack declaration, whoever controls the attacker (CR 508.1m).
    CreatureAttacks,
    /// "If you gaining life causes a triggered ability ... to trigger": the
    /// gain is the static's controller's (CR 603.2d).
    GainsLife,
}

impl AdditionalTriggers {
    pub fn of(scope: StaticScope) -> Self {
        Self {
            scope,
            condition: None,
            on: None,
            include_own_emblems: false,
        }
    }
}

/// Preserve the learned program for unconditional "you control" statics.
impl serde::Serialize for AdditionalTriggers {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let Some(condition) = &self.condition else {
            if self.on.is_some() || self.include_own_emblems {
                let mut state = serializer.serialize_struct("AdditionalTriggers", 3)?;
                state.serialize_field("scope", &self.scope)?;
                state.serialize_field("on", &self.on)?;
                state.serialize_field("include_own_emblems", &self.include_own_emblems)?;
                return state.end();
            }
            return match self
                .scope
                .inclusive_predicate(Whose::controlled_by(Actor::You))
            {
                Some(predicate) => predicate.serialize(serializer),
                None => self.scope.serialize(serializer),
            };
        };
        let mut state = serializer.serialize_struct("AdditionalTriggers", 4)?;
        state.serialize_field("scope", &self.scope)?;
        state.serialize_field("condition", condition)?;
        if self.on.is_some() || self.include_own_emblems {
            state.serialize_field("on", &self.on)?;
            state.serialize_field("include_own_emblems", &self.include_own_emblems)?;
        }
        state.end()
    }
}

/// Where a static ability finds the cards whose activated abilities it has.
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
pub enum InheritedAbilitySource {
    /// The cards this object's linked abilities exiled (CR 607.2a).
    ExiledWithSource,
    /// The cards in the graveyards of these players (CR 404).
    Graveyard(crate::ability::Actor),
}

/// A static ability (CR 604), interpreted by the rules engine.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
    strum::VariantNames,
)]
#[author(tag = "static")]
pub enum StaticAbility {
    /// Matching permanents you control may pay {T} costs of activated abilities
    /// as though they had haste (CR 302.6). They still can't attack, and gain
    /// no haste keyword.
    ActivateAbilitiesAsThoughHaste(CardPredicate),
    HasChosenCreatureType,
    /// "This land is the chosen type" (CR 305.7): the entry-chosen basic land type.
    HasChosenBasicLandType,
    BeginOnBattlefield,
    /// `BeginOnBattlefield` with the card's own terms (CR 103.6a).
    BeginOnBattlefieldWith {
        /// "...and you're not the starting player".
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        not_starting_player: bool,
        /// "...with a [kind] counter on it".
        #[serde(skip_serializing_if = "Option::is_none")]
        counter: Option<crate::permanent::CounterKind>,
        /// "If you do, exile a card from your hand."
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        exile_from_hand: bool,
    },
    /// "A deck can have any number of cards named [this card]." Functions
    /// only during deck construction and does not affect format legality (CR 113.6n).
    AnyNumberInDeck,
    HexproofFrom(SourceQuality),
    /// "This creature can't be the target of abilities from [quality] sources
    /// your opponents control" (CR 115.9): hexproof from abilities only.
    AbilitiesCantTarget(SourceQuality),
    Protection(SourceQuality),
    /// CR 702.14 — Can't be blocked while the defending player controls a
    /// land matching the predicate (`[type]walk`).
    Landwalk(CardPredicate),
    /// Each matching player has this rule while `condition` holds for the
    /// source's controller ("During your turn, your opponents can't cast spells").
    PlayerHas {
        #[author(default = Actor::You)]
        #[serde(skip_serializing_if = "Actor::is_you")]
        who: Actor,
        modification: Box<crate::effect::Modification>,
        #[serde(skip_serializing_if = "Option::is_none")]
        condition: Option<Condition>,
    },
    SpellsCantBeCountered(CardPredicate),
    /// One continuous effect whose parts may apply in different layers.
    Continuous(StaticContinuous),
    PlayPermission(Arc<StaticPlay>),
    /// The controller may cast matching spells as though they had flash,
    /// while `condition` holds as the spell is announced (CR 601.3b).
    CastSpellsAsThoughFlash {
        predicate: CardPredicate,
        /// "Creature cards you own have flash": only cards the controller owns.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        owned: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        condition: Option<Condition>,
    },
    /// Each matching permanent you control has "{T}: Add one mana of any
    /// color."
    GrantsAnyColorManaAbility(CardPredicate),
    /// "This has all activated abilities of all [matching] cards [in a zone]",
    /// read in layer 6 at this ability's timestamp (CR 613.1f). Only the
    /// abilities that function on the battlefield apply; each donor card's
    /// abilities are acquired together as one set (CR 607.5).
    HasActivatedAbilitiesOf {
        source: InheritedAbilitySource,
        predicate: CardPredicate,
    },
    /// A blocking restriction on this creature (CR 509.1b).
    BlockRestriction(BlockRestriction),
    /// An increase, reduction or alternative applied during announcement.
    CostModification(Arc<CostModification>),
    /// "This spell can't be countered" (CR 101.2): an effect that would
    /// counter it does nothing to it; it may still be targeted, and still
    /// leaves the stack when all its targets are illegal (CR 608.2b).
    CantBeCountered,
    /// "This spell can't be copied" (CR 707.10, 101.2): it stays a legal
    /// target, and an effect copying it makes nothing.
    CantBeCopied,
    /// "If [condition], you may cast this spell as though it had flash";
    /// functions from hand (see `Game::has_instant_timing`).
    FlashIf(Condition),
    /// "You can't cast this spell unless [condition]" (CR 601.3).
    CastOnlyIf(Condition),
    /// Printed foretell (CR 702.143): during its owner's turn it may be exiled
    /// face down from hand for {2}, then cast on a later turn for this cost.
    Foretell(ManaCost),
    /// Ward (CR 702.21): registration expands it into its "becomes the
    /// target" trigger, "counter it unless that player pays [cost]".
    Ward(PaymentCost),
    /// Vanishing N (CR 702.63a): the permanent enters with N time counters
    /// (none for bare vanishing, N = 0), and registration or a grant expands
    /// it into its upkeep and last-counter triggers.
    Vanishing(u8),
    /// Suspend N—[cost] (CR 702.62a): when the card's owner could begin to
    /// cast it from hand, they may pay `cost` and exile it with `time` time
    /// counters. Registration expands it into its upkeep and last-counter
    /// triggers, which function in exile.
    Suspend {
        time: u8,
        cost: ManaCost,
    },
    /// "You may look at the top card of your library any time" (CR 401.2).
    LookAtLibraryTop,
    /// Both players see the top card of this permanent's controller's library.
    RevealLibraryTop,
    /// "Equipped creature has \"...\"": an activated ability the creature
    /// this is attached to has, listed after its own in printed order.
    AttachedHas(ActivatedAbilityDefinition),
    /// Characteristics this Aura sets on the creature it enchants.
    AttachedSetsCharacteristics(SetCharacteristics),
    /// A keyword grant this card projects while on the battlefield.
    KeywordGrant(StaticKeywordGrant),
    /// An attack, block or untap restriction this card projects while on the
    /// battlefield.
    Restriction(StaticRestriction),
    /// A type grant this card projects while on the battlefield, on itself
    /// ("as long as this has three or more fire counters on it, it's an
    /// artifact creature") or on what its scope covers.
    TypeGrant(StaticTypeGrant),
    /// An exception to how a creature attacks, assigns combat damage, crews,
    /// saddles or stations.
    CreatureRule {
        scope: StaticScope,
        rule: CreatureRule,
        #[serde(skip_serializing_if = "Option::is_none")]
        condition: Option<Condition>,
    },
    /// "Creatures can't attack you unless their controller pays [cost] for
    /// each of those creatures" (CR 508.1d, 508.1h): a cost to attack this
    /// ability's controller, never a planeswalker or battle they control
    /// (CR 506.2). Paying it is optional, so it exempts the attack from
    /// attack requirements.
    AttackTax {
        cost: ManaCost,
        #[serde(skip_serializing_if = "Option::is_none")]
        condition: Option<Condition>,
    },
    /// Matching objects entering the battlefield don't cause abilities to trigger (CR 603.6a).
    SuppressEntersTriggers(CardPredicate),
    /// Damage marked on this permanent isn't removed as the turn's cleanup
    /// step ends (CR 514.2).
    KeepMarkedDamage,
    /// "As long as this has [threshold], [predicate] lands are [subtype]"
    /// (CR 305.7): they lose all other land types and abilities and have
    /// that basic land type's mana ability.
    SetsLandType(StaticLandType),
    /// "If a triggered ability of [a permanent in scope] triggers, that
    /// ability triggers an additional time" (CR 603.2d): "a [predicate] you
    /// control" (`YouControl`) or "equipped creature" (`Attached`). Each
    /// such ability adds one occurrence.
    TriggersAdditionalTime(AdditionalTriggers),
    /// A triggered ability this card grants while on the battlefield
    /// ("Other Allies you control have prowess").
    TriggeredGrant(StaticTriggeredGrant),
    /// "Untap this during each other player's untap step" (CR 502.3): it
    /// untaps in its controller's opponents' untap steps as well as theirs.
    UntapsDuringOtherUntapSteps,
    /// "You may choose not to untap this during your untap step" (CR 502.3):
    /// asked of its controller each untap step it is tapped.
    MayNotUntap,
    /// "[spells] you cast have casualty N" (CR 702.153a): each instance is
    /// its own optional sacrifice of a creature with power N or greater, and
    /// copies the spell when paid.
    SpellsHaveCasualty {
        predicate: CardPredicate,
        power: u8,
    },
    /// "[Predicate] spells you cast have [convoke, improvise or delve]": the
    /// spell is paid as though it printed `assist`.
    SpellsHaveAssist {
        predicate: crate::predicate::CardPredicate,
        assist: ManaPaymentAssist,
    },
    /// "Each [predicate] card in your hand has miracle {cost}" (CR 702.94a):
    /// its owner may reveal it as they draw it, if it's the first card they've
    /// drawn this turn, and when they do may cast it for `cost`.
    CardsInHandHaveMiracle {
        predicate: crate::predicate::CardPredicate,
        cost: crate::mana::ManaCost,
    },
    /// "[Predicate] spells you cast have web-slinging {cost}": the spell may
    /// be cast for `cost` as though it printed it. `who` casts them relative
    /// to this source's controller ("each player casts"); the cost's own
    /// "you" is the caster. It grants no zone (CR 118.9).
    SpellsHaveAlternative {
        #[author(default = Actor::You)]
        #[serde(skip_serializing_if = "Actor::is_you")]
        who: Actor,
        predicate: crate::predicate::CardPredicate,
        cost: Box<AlternativeCost>,
    },
    /// "[Predicate] spells you cast have conspire" (CR 702.78a): as such a
    /// spell is cast, its controller may tap two untapped creatures they
    /// control that share a color with it; when they do, it is copied. Each
    /// instance is paid and triggers separately (CR 702.78b).
    SpellsHaveConspire {
        predicate: crate::predicate::CardPredicate,
    },
    /// Morph [cost] (CR 702.37a): the card may be cast face down for {3},
    /// and its controller may turn the permanent face up for this cost.
    Morph(ManaCost),
}

/// A state-based action a static ability can exempt permanents from.
/// Only the exemptable subset of CR 704.5: the engine's working list of every
/// state-based action it performs is `PresentationRule`.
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
#[repr(u8)]
pub enum StateBasedAction {
    /// A planeswalker with 0 loyalty is put into its owner's graveyard
    /// (CR 704.5i).
    ZeroLoyalty = 0,
    /// A player who controls two or more legendary permanents with the same
    /// name chooses one and puts the rest into their owners' graveyards
    /// (CR 704.5j).
    LegendRule = 1,
    /// A player with 0 or less life loses the game (CR 704.5a).
    ZeroLife = 2,
}

/// Bitset of state-based actions a permanent is exempt from via layer 6.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateBasedActions(u8);

impl StateBasedActions {
    pub fn insert(&mut self, action: StateBasedAction) {
        self.0 |= 1u8 << (action as u8);
    }

    pub fn contains(self, action: StateBasedAction) -> bool {
        (self.0 & (1u8 << (action as u8))) != 0
    }
}

/// The rules boundary at which a printed static can be counted in coverage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AbilityRating {
    Application,
    Resolution,
    Listed,
}

impl StaticAbility {
    /// Every variant's name, for readers that prove they cover the whole enum.
    pub const VARIANT_NAMES: &'static [&'static str] = <Self as strum::VariantNames>::VARIANTS;

    pub fn coverage_rating(&self) -> AbilityRating {
        use crate::effect::Modification;
        match self {
            Self::KeepMarkedDamage | Self::Protection(_) | Self::Landwalk(_) => {
                AbilityRating::Application
            }
            Self::PlayerHas { modification, .. } => match modification.as_ref() {
                Modification::GrantStatic(ability) => ability.coverage_rating(),
                _ => AbilityRating::Listed,
            },
            Self::AttachedHas(_)
            | Self::GrantsAnyColorManaAbility(_)
            | Self::HasActivatedAbilitiesOf { .. }
            | Self::SetsLandType(_)
            | Self::Ward(_)
            | Self::Vanishing(_)
            | Self::TriggeredGrant(_) => AbilityRating::Resolution,
            Self::Continuous(effect) => {
                let mut rating = AbilityRating::Listed;
                for modification in &effect.modifications {
                    match modification {
                        Modification::GrantStatic(ability) => match ability.coverage_rating() {
                            AbilityRating::Application => return AbilityRating::Application,
                            AbilityRating::Resolution => rating = AbilityRating::Resolution,
                            AbilityRating::Listed => {}
                        },
                        Modification::GrantActivated(_)
                        | Modification::GrantTriggered(_)
                        | Modification::Firebending(_) => rating = AbilityRating::Resolution,
                        _ => {}
                    }
                }
                rating
            }
            _ => AbilityRating::Listed,
        }
    }

    /// "You have [modification]", unconditionally.
    pub fn controller_has(modification: crate::effect::Modification) -> Self {
        Self::PlayerHas {
            who: Actor::You,
            modification: Box::new(modification),
            condition: None,
        }
    }

    /// "[scope] [kind]", unconditionally: `restriction(StaticScope::This,
    /// Restriction::CantBlock)` is "This creature can't block."
    pub fn restriction(scope: StaticScope, kind: Restriction) -> Self {
        Self::Restriction(StaticRestriction {
            kind,
            scope,
            unless: None,
        })
    }

    /// "You may cast [predicate] spells as though they had flash."
    pub fn cast_as_though_flash(predicate: CardPredicate) -> Self {
        Self::CastSpellsAsThoughFlash {
            predicate,
            owned: false,
            condition: None,
        }
    }

    /// Flashback (CR 702.34): cast from its owner's graveyard for this cost,
    /// then exile the card when it leaves the stack.
    pub fn flashback(mana: ManaCost) -> Self {
        Self::flashback_with_extra(mana, Vec::new())
    }

    /// Flashback with a nonmana cost paid when casting via this permission.
    pub fn flashback_with_extra(mana: ManaCost, extra: Vec<PaymentCost>) -> Self {
        Self::graveyard_keyword(
            PlayKeyword::Flashback,
            PlayTerms {
                additional_costs: extra,
                ..PlayTerms::flashback(PlayCost::Mana(mana))
            },
        )
    }

    /// Disturb (CR 702.146a): cast the transformed back face from its
    /// owner's graveyard for this cost. Printed on the front face.
    pub fn disturb(mana: ManaCost) -> Self {
        Self::graveyard_keyword(
            PlayKeyword::Disturb,
            PlayTerms {
                cost: PlayCost::Mana(mana),
                face: PlayFace::TransformedBack,
                ..PlayTerms::default()
            },
        )
    }

    /// Mayhem (CR 702.187a): play a card its owner discarded this turn from
    /// their graveyard, for this mana cost if it is a spell.
    pub fn mayhem(mana: Option<ManaCost>) -> Self {
        Self::graveyard_keyword(
            PlayKeyword::Mayhem,
            PlayTerms {
                predicate: CardPredicate::default().discarded_this_turn(),
                play_lands: mana.is_none(),
                cost: mana.map_or(PlayCost::Normal, PlayCost::Mana),
                ..PlayTerms::default()
            },
        )
    }

    fn graveyard_keyword(keyword: PlayKeyword, terms: PlayTerms) -> Self {
        Self::PlayPermission(Arc::new(StaticPlay {
            keyword: Some(keyword),
            ..StaticPlay::new(PlayScope::ThisCard(ZoneType::Graveyard), terms)
        }))
    }

    pub fn play_permission(&self) -> Option<&StaticPlay> {
        match self {
            Self::PlayPermission(play) => Some(play),
            _ => None,
        }
    }

    /// The triggered abilities a keyword static stands for: Ward's "becomes
    /// the target" trigger (CR 702.21a) and Vanishing's (CR 702.63a) upkeep
    /// and last-counter triggers. Registration, copy exceptions and
    /// layer grants all add them beside the static.
    pub fn keyword_triggers(&self) -> Vec<Ability> {
        match self {
            Self::Ward(cost) => vec![Ability::ward(cost.clone())],
            Self::Vanishing(_) => Ability::vanishing().into(),
            _ => Vec::new(),
        }
    }

    pub fn protects_from(&self, matches: impl Fn(SourceQuality) -> bool) -> bool {
        matches!(self, Self::Protection(quality) if *quality == SourceQuality::Everything || matches(*quality))
    }

    /// Resolve a printed ability that refers to its linked entry choice.
    pub fn with_entry_choice(
        &self,
        choice: Option<&crate::permanent::ValueChoice>,
    ) -> Option<Self> {
        match self {
            Self::Protection(quality) => quality.with_entry_choice(choice).map(Self::Protection),
            _ => Some(self.clone()),
        }
    }

    /// A battlefield effect applying its modifications together across layers (CR 613.6).
    pub fn continuous(
        scope: StaticScope,
        condition: Option<Condition>,
        modifications: Vec<crate::effect::Modification<EffectValue>>,
    ) -> Self {
        Self::Continuous(StaticContinuous {
            scope,
            condition,
            characteristic_defining: false,
            modifications,
        })
    }

    /// A characteristic-defining ability (CR 604.3, layer 7a) on this object.
    pub fn cda(modifications: Vec<crate::effect::Modification<EffectValue>>) -> Self {
        Self::Continuous(StaticContinuous {
            scope: StaticScope::This,
            condition: None,
            characteristic_defining: true,
            modifications,
        })
    }
}

/// Which blocks a creature's blocking restriction forbids (CR 509.1b).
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
pub enum BlockRestriction {
    /// "This creature can't block [predicate] creatures" with a nonempty attacker
    /// predicate (CR 509.1b). An unconditional "can't block" is
    /// `StaticAbility::restriction(StaticScope::This, Restriction::CantBlock)`.
    CantBlock(CardPredicate),
    /// "This creature can't be blocked by [predicate] creatures."
    CantBeBlockedBy(CardPredicate),
}

fn serialize_mana_bare<S: serde::Serializer>(
    cost: &PaymentCost,
    out: S,
) -> Result<S::Ok, S::Error> {
    match cost {
        PaymentCost::Mana(mana) => serde::Serialize::serialize(mana, out),
        other => serde::Serialize::serialize(other, out),
    }
}

impl AdditionalCost {
    /// Kicker paid with mana.
    pub fn kicker(cost: ManaCost) -> Self {
        Self::Kicker(PaymentCost::Mana(cost))
    }
}

/// An additional cost of casting a spell (CR 601.2b, 601.2f).
// Definitions are built once per content pack, so the sacrifice predicate's
// size costs nothing; boxing it would only add noise to card authoring.
#[allow(clippy::large_enum_variant)]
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
pub enum AdditionalCost {
    /// A mandatory additional cost ("As an additional cost to cast this
    /// spell, sacrifice a creature", "pay 5 life or pay {2}", "forage or
    /// pay {B}", "waterbend {X}"). An `AnyOf` is one alternative per way
    /// to pay, announced with the spell (CR 601.2b).
    Pay(PaymentCost),
    /// Kicker (CR 702.33): an optional cost chosen while casting. Mana
    /// kickers serialize as the bare mana cost.
    #[serde(serialize_with = "serialize_mana_bare")]
    Kicker(PaymentCost),
    /// "As an additional cost to cast this spell, you may [cost]" that is not
    /// kicker (e.g. "you may blight 1", "you may waterbend {4}", teamwork's
    /// `PaymentCost::teamwork`): chosen like kicker, which marks the spell
    /// kicked.
    Optional(PaymentCost),
    /// "You may cast this spell as though it had flash if you [pay cost] as
    /// an additional cost to cast it" (CR 601.2b, 118.8): mana or not
    /// (behold). Mana serializes as the bare mana cost.
    #[serde(serialize_with = "serialize_mana_bare")]
    FlashSurcharge(PaymentCost),
    /// Replicate (CR 702.56): an optional cost paid any number of times,
    /// announced like X (stored on `CastChoices.replicate` / `SpellOnStack.replicate`,
    /// independent of announced X). When the
    /// spell is cast, a trigger copies it once per payment; each copy may
    /// take new targets. Payments add to the total cost, not the mana value.
    Replicate(ManaCost),
    /// Bargain (CR 702.166): "You may sacrifice an artifact, enchantment, or
    /// token as you cast this spell." Chosen like kicker, which marks the
    /// spell kicked ("if this spell was bargained").
    Bargain,
    /// Gift (CR 702.174): the caster may promise an opponent a gift as the
    /// spell is cast. Chosen like kicker, which marks the spell kicked ("if
    /// the gift was promised"); the opponent gets it before the spell's other
    /// effects as it resolves.
    Gift(GiftKind),
}

/// An alternative cost of casting a spell (CR 118.9): paid rather than the
/// mana cost, one at most per cast (CR 118.9a). It composes with additional
/// costs (CR 118.9d) and leaves the mana value unchanged (CR 118.9c).
#[allow(clippy::large_enum_variant)]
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
pub enum AlternativeCost {
    /// "You may [cost] rather than pay this spell's mana cost [if
    /// condition]": a mana price (Blasphemous Edict's {B}), or a non-mana
    /// cost (Force of Negation's exile of a blue card from hand, offered
    /// only when it is not your turn).
    Pay {
        cost: PaymentCost,
        #[serde(skip_serializing_if = "Option::is_none")]
        condition: Option<Box<Condition>>,
    },
    /// Evoke (CR 702.74a). The sacrifice is `Ability::evoke()`.
    Evoke(ManaCost),
    /// Dash (CR 702.109a): "You may cast this spell for [cost]." The creature
    /// has haste and returns to its owner's hand at the next end step; the engine
    /// grants both when the dashed spell resolves (`schedule_dash_return`).
    Dash(ManaCost),
    /// Sneak (CR 702.190a): "You may cast this spell for [cost] if you also
    /// return an unblocked attacker you control to its owner's hand during
    /// the declare blockers step." Not a yes-or-no choice: the cast is
    /// forced to sneak exactly when timing needs it.
    Sneak(ManaCost),
    /// Web-slinging (CR 702.188a): "You may cast this spell by paying
    /// [cost] and returning a tapped creature you control to its owner's
    /// hand rather than paying its mana cost."
    WebSlinging(ManaCost),
    /// Cleave (CR 702.148): "You may cast this spell by paying [cost] rather
    /// than paying its mana cost." A cleaved cast selects the card's
    /// [`InsetSpell::Cleave`] text, which keeps this ability.
    Cleave(ManaCost),
    /// Overload (CR 702.96a): "You may choose to pay [cost] rather than pay
    /// this spell's mana cost." An overloaded cast selects the card's
    /// [`InsetSpell::Overload`] text, with "target" changed to "each".
    Overload(ManaCost),
}

/// A keyword whose alternative cost also changes the spell's text (CR 612.1).
/// The caster chooses it with the text, never at a cost prompt.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum TextSwap {
    /// CR 702.148a.
    Cleave,
    /// CR 702.96a.
    Overload,
}

impl TextSwap {
    /// The keyword as rules text spells it.
    pub fn word(self) -> &'static str {
        match self {
            Self::Cleave => "cleave",
            Self::Overload => "overload",
        }
    }
}

impl AlternativeCost {
    /// "Rather than pay this spell's mana cost, pay `cost`."
    pub fn pay_mana(cost: ManaCost, condition: Condition) -> Self {
        Self::Pay {
            cost: PaymentCost::Mana(cost),
            condition: Some(Box::new(condition)),
        }
    }

    /// "If it's not your turn, you may exile a [predicate] card from your
    /// hand rather than pay this spell's mana cost."
    pub fn exile_from_hand_off_turn(predicate: crate::predicate::CardPredicate) -> Self {
        Self::Pay {
            cost: PaymentCost::ExileFromHand(Box::new(predicate)),
            condition: Some(Box::new(Condition::not(Condition::YourTurn))),
        }
    }

    /// The mana this alternative replaces the mana cost with; none for an
    /// alternative that costs no mana.
    pub fn mana(&self) -> ManaCost {
        match self {
            Self::Pay { cost, .. } => cost.mana().unwrap_or_default(),
            Self::Evoke(cost)
            | Self::Dash(cost)
            | Self::Sneak(cost)
            | Self::WebSlinging(cost)
            | Self::Cleave(cost)
            | Self::Overload(cost) => cost.clone(),
        }
    }

    /// The non-mana cost paid with this alternative's mana: web-slinging's
    /// return of a tapped creature (CR 702.188a), sneak's return of an
    /// unblocked attacker (CR 702.190a), or a `Pay` cost that spends no mana.
    pub fn nonmana(&self) -> Option<PaymentCost> {
        match self {
            Self::WebSlinging(_) => Some(PaymentCost::ReturnToHand(SacrificeCost {
                count: 1,
                predicate: crate::predicate::CardPredicate {
                    card_types_any: vec![CardType::Creature],
                    tapped: true,
                    ..Default::default()
                },
                another: false,
                attached_to_source: false,
            })),
            Self::Sneak(_) => Some(Self::creature_return()),
            Self::Pay { cost, .. } if cost.mana().is_none() => Some(cost.clone()),
            _ => None,
        }
    }

    /// The return of one creature you control that sneak (CR 702.190a) and
    /// beam me up (CR 702.196a) pay. Which creatures may be chosen depends on
    /// the keyword.
    pub fn creature_return() -> PaymentCost {
        PaymentCost::ReturnToHand(SacrificeCost {
            count: 1,
            predicate: crate::predicate::CardPredicate::creature(),
            another: false,
            attached_to_source: false,
        })
    }

    /// The predicate of the card this alternative exiles from its caster's
    /// hand as it is paid.
    pub fn exile_from_hand(&self) -> Option<&crate::predicate::CardPredicate> {
        let Self::Pay { cost, .. } = self else {
            return None;
        };
        let parts = match cost {
            PaymentCost::All(parts) => parts.as_slice(),
            cost => std::slice::from_ref(cost),
        };
        parts.iter().find_map(|part| match part {
            PaymentCost::ExileFromHand(predicate) => Some(&**predicate),
            _ => None,
        })
    }

    /// The life paid alongside this alternative's other costs (Force of
    /// Will's "pay 1 life and exile a blue card").
    pub fn life(&self) -> u32 {
        let Self::Pay {
            cost: PaymentCost::All(parts),
            ..
        } = self
        else {
            return 0;
        };
        parts
            .iter()
            .map(|part| match part {
                PaymentCost::Life(life) => *life,
                _ => 0,
            })
            .sum()
    }

    /// The text change this alternative comes with, and its mana price.
    pub fn text_swap(&self) -> Option<(TextSwap, &ManaCost)> {
        match self {
            Self::Cleave(cost) => Some((TextSwap::Cleave, cost)),
            Self::Overload(cost) => Some((TextSwap::Overload, cost)),
            _ => None,
        }
    }

    /// The condition under which this alternative is offered.
    pub fn condition(&self) -> Option<&Condition> {
        match self {
            Self::Pay { condition, .. } => condition.as_deref(),
            _ => None,
        }
    }

    /// The keyword a spell cast this way records as `cast_with`.
    pub fn keyword(&self) -> Option<PlayKeyword> {
        match self {
            Self::Sneak(_) => Some(PlayKeyword::Sneak),
            Self::Evoke(_) => Some(PlayKeyword::Evoke),
            Self::Dash(_) => Some(PlayKeyword::Dash),
            Self::Pay { .. } | Self::WebSlinging(_) | Self::Cleave(_) | Self::Overload(_) => None,
        }
    }

    /// Whether some way of paying this cost spends mana.
    pub fn may_spend_mana(&self) -> bool {
        let spends = |cost: &ManaCost| cost.mana_value > 0 || cost.x > 0;
        match self {
            Self::Pay { cost, .. } => cost.may_spend_mana(),
            Self::Evoke(cost)
            | Self::Dash(cost)
            | Self::Sneak(cost)
            | Self::WebSlinging(cost)
            | Self::Cleave(cost)
            | Self::Overload(cost) => spends(cost),
        }
    }
}

/// A way to help pay a spell's mana cost without mana (CR 702.51, 702.66,
/// 702.126), applied to the total cost (CR 601.2f) as it is paid (CR 601.2h).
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
#[repr(u8)]
pub enum ManaPaymentAssist {
    /// Convoke: each creature its caster taps pays for {1} or one mana of
    /// that creature's color.
    Convoke = 1,
    /// Improvise: each artifact its caster taps pays for {1}.
    Improvise = 2,
    /// Delve: each card its caster exiles from their graveyard pays for {1}.
    Delve = 4,
}

impl ManaPaymentAssist {
    pub const ALL: [Self; 3] = [Self::Convoke, Self::Improvise, Self::Delve];
}

/// A spell's mana payment assists as an inline bitset (no allocation on the
/// casting path). Serializes as a sequence in [`ManaPaymentAssist::ALL`] order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, crate::walk::Walk)]
pub struct ManaPaymentAssists(u8);

impl ManaPaymentAssists {
    pub fn new(assists: impl IntoIterator<Item = ManaPaymentAssist>) -> Self {
        Self(assists.into_iter().fold(0, |bits, a| bits | a as u8))
    }

    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }

    pub fn has(self, assist: ManaPaymentAssist) -> bool {
        self.0 & assist as u8 != 0
    }

    pub fn iter(self) -> impl Iterator<Item = ManaPaymentAssist> {
        ManaPaymentAssist::ALL
            .into_iter()
            .filter(move |assist| self.has(*assist))
    }
}

impl serde::Serialize for ManaPaymentAssists {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

/// The printed spell chosen at announcement and retained through resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, crate::walk::Walk)]
pub enum SpellProfile {
    #[default]
    Front,
    Adventure,
    Omen,
    BackFace,
    /// Cast for the alternative cost that changes its text (CR 702.96a,
    /// 702.148a).
    Swapped(TextSwap),
    /// Cast face down as a morph (CR 702.37c, 708.4).
    FaceDown,
}

impl SpellProfile {
    pub fn is_front(&self) -> bool {
        *self == Self::Front
    }
}

impl serde::Serialize for SpellProfile {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Existing pending casts and stack witnesses record the Adventure flag.
        match self {
            Self::Front | Self::Adventure => serializer.serialize_bool(*self == Self::Adventure),
            Self::Omen => serializer.serialize_unit_variant("SpellProfile", 2, "Omen"),
            Self::BackFace => serializer.serialize_unit_variant("SpellProfile", 3, "BackFace"),
            Self::Swapped(TextSwap::Cleave) => {
                serializer.serialize_unit_variant("SpellProfile", 4, "Cleaved")
            }
            Self::Swapped(TextSwap::Overload) => {
                serializer.serialize_unit_variant("SpellProfile", 6, "Overloaded")
            }
            Self::FaceDown => serializer.serialize_unit_variant("SpellProfile", 5, "FaceDown"),
        }
    }
}

/// The second spell printed on a physical card.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    crate::walk::Walk,
)]
pub enum InsetSpell {
    Adventure(Arc<PrintedCharacteristics>),
    Omen(Arc<PrintedCharacteristics>),
    Prepared(Arc<PrintedCharacteristics>),
    /// The card's text with every bracketed word removed, cast for its cleave
    /// cost (CR 702.148a). It is the same card: name, cost, types and the
    /// cleave ability itself stay.
    Cleave(Arc<PrintedCharacteristics>),
    /// The card's text with "target" changed to "each", cast for its overload
    /// cost (CR 702.96a). The rest of the card stays, as for cleave.
    Overload(Arc<PrintedCharacteristics>),
}

impl InsetSpell {
    /// A prepared spell is cast from its linked copy in exile.
    pub fn casting_profile(&self) -> Option<SpellProfile> {
        match self {
            Self::Adventure(_) => Some(SpellProfile::Adventure),
            Self::Omen(_) => Some(SpellProfile::Omen),
            Self::Cleave(_) => Some(SpellProfile::Swapped(TextSwap::Cleave)),
            Self::Overload(_) => Some(SpellProfile::Swapped(TextSwap::Overload)),
            Self::Prepared(_) => None,
        }
    }

    pub fn characteristics(&self) -> &Arc<PrintedCharacteristics> {
        match self {
            Self::Adventure(program)
            | Self::Omen(program)
            | Self::Prepared(program)
            | Self::Cleave(program)
            | Self::Overload(program) => program,
        }
    }
}

/// An object as printed (CR 108.4, 111.3): what cards and tokens share,
/// before any continuous effect. It is the input to the layer system;
/// `Game::characteristics(id)` is the layered view computed from it. Identity
/// (key, Scryfall id) belongs to the [`CardDefinition`] or [`TokenDefinition`]
/// that prints it, and token status to its [`ObjectDefinition`] and game
/// objects, so a copy effect copies these values and nothing else.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    crate::walk::Walk,
)]
pub struct PrintedCharacteristics {
    pub name: String,
    pub mana_cost: Option<ManaCost>,
    /// Explicit colors of an object without a mana cost: a token's, or a
    /// card's color indicator (CR 204).
    pub color_override: Option<Colors>,
    pub supertypes: Vec<String>,
    pub types: CardTypes,
    pub subtypes: Vec<String>,
    pub power: Option<i32>,
    pub toughness: Option<i32>,
    /// Printed starting loyalty (CR 306.5b), including zero.
    pub loyalty: Option<i32>,
    pub keywords: Keywords,
    /// Additional costs of casting this spell (CR 601.2b, 601.2f).
    pub additional_costs: Vec<AdditionalCost>,
    /// Alternative costs of casting this spell (CR 118.9).
    pub alternative_costs: Vec<AlternativeCost>,
    /// Convoke, improvise and delve (CR 601.2h).
    pub mana_assists: ManaPaymentAssists,
    pub spell_effects: Program,
    pub abilities: Vec<Ability>,
    pub activated_abilities: Vec<ActivatedAbilityDefinition>,
    /// Outputs of the permanent's one bare-tap mana ability. Entries add
    /// together; they are not separate abilities.
    pub mana_abilities: Vec<ManaAbility>,
    pub triggered_mana_abilities: Vec<TriggeredManaAbility>,
    /// Static abilities (CR 604), in printed order.
    pub statics: Vec<StaticAbility>,
    /// Replacement/prevention definitions consumed by the proposed-event
    /// pipeline.
    pub replacement_effects: Vec<ReplacementEffect>,
    pub inset: Option<InsetSpell>,
    /// Immutable printed text shared by this face and its observation rows.
    pub text_box: Arc<str>,
    /// The other catalog face can be cast in its own right (CR 712.8b).
    pub modal_back: bool,
}

/// A card (CR 108.1), as its set file writes it.
#[derive(
    managym_state_derive::Authoring,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    crate::catalog_bin::CatalogBin,
)]
pub struct CardDefinition {
    /// `<set>.<card>`: the set file of the card's first printing and its slug.
    pub key: &'static str,
    /// Scryfall card-object id of the printing in `key`'s set; Oracle text,
    /// rulings and images are reachable from it. Play never reads it.
    pub scryfall_id: &'static str,
    #[author(flatten)]
    pub printed: PrintedCharacteristics,
    /// The back face of a transforming double-faced card (CR 712.1),
    /// registered by the content pack as its own row after the front.
    pub back_face: Option<Box<PrintedCharacteristics>>,
}

/// A token definition (CR 111.1): not a card, so it has its own catalog,
/// keyed `token.<name>`. Effects create tokens by key, so two tokens may
/// share a printed name.
#[derive(
    managym_state_derive::Authoring, Clone, Debug, PartialEq, Eq, crate::catalog_bin::CatalogBin,
)]
pub struct TokenDefinition {
    /// `token.<name>`, unique in the token catalog.
    pub key: &'static str,
    /// Scryfall card-object id of the token's first token printing; `None`
    /// only for a token with no printing.
    pub scryfall_id: Option<&'static str>,
    /// What every token created from this definition starts with.
    #[author(flatten)]
    pub printed: PrintedCharacteristics,
}

/// The name of a token whose creating effect gives it none: its subtypes
/// followed by "Token" (CR 111.4), such as "Dwarf Berserker Token", or just
/// "Token" when it has no subtypes. A token the effect names, or one copying
/// an object (CR 707.2), keeps that name instead.
pub fn default_token_name(subtypes: &[String]) -> String {
    if subtypes.is_empty() {
        "Token".into()
    } else {
        format!("{} Token", subtypes.join(" "))
    }
}

/// An emblem's catalog identity and its abilities (CR 114).
#[derive(
    managym_state_derive::Authoring, Clone, Debug, PartialEq, Eq, crate::catalog_bin::CatalogBin,
)]
pub struct EmblemDefinition {
    pub key: &'static str,
    /// Public label of the emblem printing, separate from its rules name.
    pub label: &'static str,
    #[author(flatten)]
    pub printed: PrintedCharacteristics,
}

/// The combined back face of a meld pair (CR 713.5c), as its set file writes it.
#[derive(
    managym_state_derive::Authoring, Clone, Debug, PartialEq, Eq, crate::catalog_bin::CatalogBin,
)]
pub struct MeldResultDefinition {
    /// A set-file key when assigned, otherwise empty.
    pub key: &'static str,
    pub scryfall_id: &'static str,
    #[author(flatten)]
    pub printed: PrintedCharacteristics,
}

/// Catalogs and printing indexes supplied by the linked card sets.
#[derive(Clone, Copy)]
pub struct CardSets {
    pub cards: fn() -> &'static [CardDefinition],
    pub tokens: fn() -> &'static [TokenDefinition],
    pub emblems: fn() -> &'static [EmblemDefinition],
    /// The combined back-face definitions of meld pairs (CR 713.5c).
    pub meld_results: fn() -> Vec<MeldResultDefinition>,
    pub cards_printed_in: fn(&str) -> Option<&'static BTreeSet<&'static str>>,
    pub cards_in_booster: fn(&str) -> Option<&'static BTreeSet<&'static str>>,
    /// Every set's Play Booster table, sorted by set code.
    pub collations: fn() -> &'static [crate::collation::SetCollation],
}

/// The definition a catalog row or snapshot holds. Its object kind is
/// separate from its copiable characteristics.
#[derive(Clone, Debug, PartialEq, Eq, crate::walk::Walk)]
pub struct ObjectDefinition {
    /// Display label for an unnamed catalog object.
    pub label: Option<&'static str>,
    /// The definition key, empty when unassigned.
    pub key: &'static str,
    pub scryfall_id: Option<&'static str>,
    /// Shared with every object instantiated from this row.
    pub printed: Arc<PrintedCharacteristics>,
    /// The kind of object instantiated from this row.
    pub kind: crate::game_object::ObjectKind,
    /// The printed name of this front face's back face, registered as the
    /// next row.
    pub back_face: Option<String>,
}

impl ObjectDefinition {
    pub fn registry_name(&self) -> &str {
        self.label.unwrap_or(&self.printed.name)
    }

    /// The front face of `card` as a row; its back face is registered apart.
    pub fn card(card: &CardDefinition) -> Self {
        Self {
            label: None,
            key: card.key,
            scryfall_id: (!card.scryfall_id.is_empty()).then_some(card.scryfall_id),
            printed: Arc::new(card.printed.clone()),
            kind: crate::game_object::ObjectKind::Card,
            back_face: card.back_face.as_ref().map(|face| face.name.clone()),
        }
    }

    /// A row with no identity of its own: a back face.
    pub fn face(printed: PrintedCharacteristics) -> Self {
        Self {
            label: None,
            key: "",
            scryfall_id: None,
            printed: Arc::new(printed),
            kind: crate::game_object::ObjectKind::Card,
            back_face: None,
        }
    }

    pub fn token(token: &TokenDefinition) -> Self {
        Self {
            label: None,
            key: token.key,
            scryfall_id: token.scryfall_id,
            printed: Arc::new(token.printed.clone()),
            kind: crate::game_object::ObjectKind::Token,
            back_face: None,
        }
    }
}

/// The serialized row, field for field as the content digest, learning
/// tokens and match-state hashes have always read it (struct name included):
/// printed characteristics with token status between `color_override` and
/// `replacement_effects`, and the back face by name. Identity is never
/// serialized.
#[derive(serde::Serialize)]
#[serde(rename = "CardDefinition")]
struct DefinitionWire<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    adventure: Option<&'a PrintedCharacteristics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    omen: Option<&'a PrintedCharacteristics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prepared: Option<&'a PrintedCharacteristics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleave: Option<&'a PrintedCharacteristics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    overload: Option<&'a PrintedCharacteristics>,
    name: &'a String,
    mana_cost: &'a Option<ManaCost>,
    types: &'a CardTypes,
    supertypes: &'a Vec<String>,
    subtypes: &'a Vec<String>,
    abilities: &'a Vec<Ability>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    statics: &'a Vec<StaticAbility>,
    mana_abilities: &'a Vec<ManaAbility>,
    triggered_mana_abilities: &'a Vec<TriggeredManaAbility>,
    activated_abilities: &'a Vec<ActivatedAbilityDefinition>,
    spell_effects: &'a Program,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    alternative_costs: &'a Vec<AlternativeCost>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    additional_costs: &'a Vec<AdditionalCost>,
    #[serde(skip_serializing_if = "ManaPaymentAssists::is_empty")]
    mana_assists: ManaPaymentAssists,
    keywords: &'a Keywords,
    color_override: &'a Option<Colors>,
    is_token: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    is_emblem: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    replacement_effects: &'a Vec<ReplacementEffect>,
    text_box: &'a str,
    power: &'a Option<i32>,
    toughness: &'a Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    loyalty: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    back_face: Option<&'a str>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    modal_back: bool,
}

impl PrintedCharacteristics {
    /// Give this object `ability` with the triggered abilities it stands for.
    pub fn add_static(&mut self, ability: StaticAbility) {
        self.abilities.extend(ability.keyword_triggers());
        self.statics.push(ability);
    }

    /// CR 702.73a, 205.3d: changeling defines the creature types of this face
    /// in every zone while it has a type that can carry creature subtypes.
    #[inline]
    pub fn has_all_creature_types(&self) -> bool {
        self.keywords.has(Keyword::Changeling) && self.types.has_creature_subtypes()
    }

    pub fn creature_types(&self) -> super::subtype::CreatureTypes {
        if !self.types.has_creature_subtypes() {
            super::subtype::CreatureTypes::default()
        } else if self.has_all_creature_types() {
            super::subtype::CreatureTypes::All
        } else {
            super::subtype::CreatureTypes::among(&self.subtypes)
        }
    }

    #[inline]
    pub fn has_subtype(&self, subtype: &str) -> bool {
        self.subtypes.iter().any(|name| name == subtype)
            || (self.has_all_creature_types() && super::subtype::is_creature_type(subtype))
    }

    pub fn spell_profiles(&self) -> impl Iterator<Item = SpellProfile> {
        self.cast_profiles(true)
    }

    /// The spell profiles, skipping the morph scan when `may_morph` is false
    /// (no card in the match has morph).
    pub fn cast_profiles(&self, may_morph: bool) -> impl Iterator<Item = SpellProfile> {
        debug_assert!(may_morph || self.morph().is_none());
        std::iter::once(SpellProfile::Front)
            .chain(self.inset.as_ref().and_then(InsetSpell::casting_profile))
            .chain(
                may_morph
                    .then(|| self.morph().map(|_| SpellProfile::FaceDown))
                    .flatten(),
            )
            .chain(self.casts_back_face().then_some(SpellProfile::BackFace))
    }

    /// Whether this card has morph or suspend (CR 702.37a, 702.62a).
    pub fn may_morph_or_suspend(&self) -> bool {
        self.statics.iter().any(|ability| {
            matches!(
                ability,
                StaticAbility::Morph(_) | StaticAbility::Suspend { .. }
            )
        })
    }

    pub fn inset_definition(&self, profile: SpellProfile) -> Option<&Arc<Self>> {
        if profile == SpellProfile::FaceDown {
            return self.morph().map(|_| Self::face_down());
        }
        self.inset
            .as_ref()
            .filter(|inset| inset.casting_profile() == Some(profile))
            .map(InsetSpell::characteristics)
    }

    fn wire<'a>(
        &'a self,
        kind: crate::game_object::ObjectKind,
        back_face: Option<&'a str>,
    ) -> DefinitionWire<'a> {
        DefinitionWire {
            adventure: self
                .inset_definition(SpellProfile::Adventure)
                .map(Arc::as_ref),
            omen: self.inset_definition(SpellProfile::Omen).map(Arc::as_ref),
            prepared: match &self.inset {
                Some(InsetSpell::Prepared(spell)) => Some(spell),
                _ => None,
            },
            cleave: self
                .inset_definition(SpellProfile::Swapped(TextSwap::Cleave))
                .map(Arc::as_ref),
            overload: self
                .inset_definition(SpellProfile::Swapped(TextSwap::Overload))
                .map(Arc::as_ref),
            name: &self.name,
            mana_cost: &self.mana_cost,
            types: &self.types,
            supertypes: &self.supertypes,
            subtypes: &self.subtypes,
            abilities: &self.abilities,
            statics: &self.statics,
            mana_abilities: &self.mana_abilities,
            triggered_mana_abilities: &self.triggered_mana_abilities,
            activated_abilities: &self.activated_abilities,
            spell_effects: &self.spell_effects,
            alternative_costs: &self.alternative_costs,
            additional_costs: &self.additional_costs,
            mana_assists: self.mana_assists,
            keywords: &self.keywords,
            color_override: &self.color_override,
            is_token: matches!(
                kind,
                crate::game_object::ObjectKind::Token | crate::game_object::ObjectKind::Copy
            ),
            is_emblem: kind == crate::game_object::ObjectKind::Emblem,
            replacement_effects: &self.replacement_effects,
            text_box: &self.text_box,
            power: &self.power,
            toughness: &self.toughness,
            loyalty: self.loyalty,
            back_face,
            modal_back: self.modal_back,
        }
    }
}

impl serde::Serialize for ObjectDefinition {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.printed
            .wire(self.kind, self.back_face.as_deref())
            .serialize(serializer)
    }
}

/// Copiable values alone, in the row's shape: not a token, no back face.
impl serde::Serialize for PrintedCharacteristics {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.wire(crate::game_object::ObjectKind::Card, None)
            .serialize(serializer)
    }
}

/// Reads of a card's, token's or row's printed characteristics.
impl std::ops::Deref for CardDefinition {
    type Target = PrintedCharacteristics;

    fn deref(&self) -> &Self::Target {
        &self.printed
    }
}

impl std::ops::Deref for TokenDefinition {
    type Target = PrintedCharacteristics;

    fn deref(&self) -> &Self::Target {
        &self.printed
    }
}

impl std::ops::Deref for ObjectDefinition {
    type Target = PrintedCharacteristics;

    fn deref(&self) -> &Self::Target {
        &self.printed
    }
}

/// What a promised gift gives the opponent (CR 702.174b).
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum GiftKind {
    /// "Gift a Treasure": the opponent creates a Treasure token.
    Treasure,
}

impl GiftKind {
    /// The token the promised opponent creates.
    pub fn token(self) -> &'static str {
        match self {
            Self::Treasure => "token.treasure",
        }
    }

    /// The gift as the card names it ("a Treasure").
    pub fn name(self) -> &'static str {
        match self {
            Self::Treasure => "a Treasure",
        }
    }
}

impl AdditionalCost {
    /// Precedence among the yes-or-no additional costs one spell may offer
    /// (CR 601.2b): lower asks first. An answer sets
    /// `CastChoices.kicked`, except the flash surcharge. `None` for costs
    /// that are not a choice.
    pub fn tail_choice_rank(&self) -> Option<u8> {
        match self {
            Self::FlashSurcharge(_) => Some(0),
            Self::Optional(PaymentCost::TapPower {
                toward: Toward::Teamwork,
                ..
            }) => Some(5),
            Self::Bargain => Some(6),
            Self::Gift(_) => Some(7),
            Self::Kicker(_) | Self::Optional(_) => Some(8),
            Self::Pay(_) | Self::Replicate(_) => None,
        }
    }

    /// Whether answering this cost is a yes-or-no choice of the cast.
    pub fn is_cast_choice(&self) -> bool {
        self.tail_choice_rank().is_some()
    }

    /// Whether some way of paying this cost spends mana.
    pub fn may_spend_mana(&self) -> bool {
        let spends = |cost: &ManaCost| cost.mana_value > 0 || cost.x > 0;
        match self {
            Self::Pay(cost)
            | Self::Kicker(cost)
            | Self::Optional(cost)
            | Self::FlashSurcharge(cost) => cost.may_spend_mana(),
            Self::Replicate(cost) => spends(cost),
            Self::Bargain | Self::Gift(_) => false,
        }
    }

    /// Whether taking this cost sets the stack's `kicked` bit: exactly the
    /// optional additional costs (CR 118.8). Never the flash surcharge, and
    /// never an alternative cost.
    pub fn marks_kicked(&self) -> bool {
        match self {
            Self::Kicker(_) | Self::Optional(_) | Self::Bargain | Self::Gift(_) => true,
            Self::FlashSurcharge(_) | Self::Pay(_) | Self::Replicate(_) => false,
        }
    }

    /// The word for a spell cast with this cost taken, as a participle
    /// ("kicked") and as the cost itself ("kicker"); `Some` exactly when the
    /// cost [`marks_kicked`](Self::marks_kicked).
    pub fn kicked_words(&self) -> Option<(&'static str, &'static str)> {
        Some(match self {
            Self::Kicker(_) => ("kicked", "kicker"),
            Self::Optional(PaymentCost::TapPower {
                toward: Toward::Teamwork,
                ..
            }) => ("cast using teamwork", "teamwork"),
            Self::Optional(_) => ("cast with its optional cost paid", "optional cost"),
            Self::Bargain => ("bargained", "bargain"),
            Self::Gift(_) => ("cast with its gift promised", "gift"),
            Self::FlashSurcharge(_) | Self::Pay(_) | Self::Replicate(_) => return None,
        })
    }

    /// Whether this is kicker, rather than a plain optional additional cost.
    pub fn is_kicker(&self) -> bool {
        matches!(self, Self::Kicker(_))
    }
}

impl PrintedCharacteristics {
    /// CR 117.1a, 702.8 — Instants and cards with flash use instant timing.
    /// Printed instant timing; a conditional `StaticAbility::FlashIf` is checked by
    /// `Game::has_instant_timing`.
    #[inline]
    pub fn is_instant_speed(&self) -> bool {
        self.types.is_instant() || self.keywords.has(Keyword::Flash)
    }

    /// Modes are announced before targets (CR 601.2b-c).
    pub fn spell_modes(&self) -> Option<&Modes> {
        self.spell_effects.modes()
    }

    pub fn spell_effects_for_modes(&self, chosen: &[usize]) -> Vec<Effect> {
        // Counted first: collecting the flattened iterator regrows large effects.
        let selected = self.spell_effects.in_modes(chosen);
        let mut effects = Vec::with_capacity(selected.clone().count());
        effects.extend(selected.cloned());
        effects
    }

    pub fn target_requirements_for_modes(&self, chosen: &[usize]) -> Cow<'_, [TargetRequirement]> {
        if chosen.is_empty() {
            return self.target_requirements();
        }
        effect_target_requirements(self.spell_effects.in_modes(chosen))
    }

    /// Explicit clauses bind distinct targets; repeated effects on "that"
    /// target share the inferred single clause.
    pub fn target_requirements(&self) -> Cow<'_, [TargetRequirement]> {
        // Modal spells declare no target until their modes are announced.
        effect_target_requirements(self.spell_effects.in_modes(&[]))
    }

    /// `target_requirements`, borrowed.
    pub fn target_clauses(&self) -> TargetClauses<'_> {
        effect_target_clauses(self.spell_effects.in_modes(&[]))
    }

    pub fn target_clauses_for_modes(&self, chosen: &[usize]) -> TargetClauses<'_> {
        effect_target_clauses(self.spell_effects.in_modes(chosen))
    }

    /// A Saga (CR 715.1): an enchantment with the Saga subtype.
    pub fn is_saga(&self) -> bool {
        self.types.is_enchantment() && self.subtypes.iter().any(|subtype| subtype == "Saga")
    }

    /// The mana an optional cost adds, for readers that only see a price:
    /// a mana kicker, or the generic mana of an optional waterbend.
    pub fn optional_cost(&self) -> Option<Cow<'_, ManaCost>> {
        self.additional_costs.iter().find_map(|cost| match cost {
            AdditionalCost::Kicker(PaymentCost::Mana(kicker)) => Some(Cow::Borrowed(kicker)),
            AdditionalCost::Optional(PaymentCost::Waterbend { generic, x: 0 }) => {
                Some(Cow::Owned(ManaCost::default().with_generic(*generic)))
            }
            _ => None,
        })
    }

    /// A mana kicker as a price, for readers that weigh its colored pips.
    pub fn kicker_mana(&self) -> Option<&ManaCost> {
        self.additional_costs.iter().find_map(|cost| match cost {
            AdditionalCost::Kicker(PaymentCost::Mana(kicker)) => Some(kicker),
            _ => None,
        })
    }

    /// The optional additional cost a kicked cast pays: kicker (mana or
    /// otherwise), "you may blight 1", an optional waterbend, or teamwork.
    pub fn optional_payment(&self) -> Option<&PaymentCost> {
        self.additional_costs.iter().find_map(|cost| match cost {
            AdditionalCost::Kicker(cost) | AdditionalCost::Optional(cost) => Some(cost),
            _ => None,
        })
    }

    /// Whether the spell offers any yes-or-no cost choice.
    pub fn has_cast_choice(&self) -> bool {
        self.additional_costs
            .iter()
            .any(AdditionalCost::is_cast_choice)
    }

    /// The cost a catalog reader names when it sees `kicked`: the first
    /// cost that sets the bit, by [`AdditionalCost::tail_choice_rank`].
    pub fn kicked_cost(&self) -> Option<&AdditionalCost> {
        self.additional_costs
            .iter()
            .filter(|cost| cost.marks_kicked())
            .min_by_key(|cost| cost.tail_choice_rank())
    }

    pub fn flash_surcharge(&self) -> Option<&PaymentCost> {
        self.additional_costs.iter().find_map(|cost| match cost {
            AdditionalCost::FlashSurcharge(cost) => Some(cost),
            _ => None,
        })
    }

    /// The gift the caster may promise (CR 702.174).
    pub fn gift(&self) -> Option<GiftKind> {
        self.additional_costs.iter().find_map(|cost| match cost {
            AdditionalCost::Gift(gift) => Some(*gift),
            _ => None,
        })
    }

    /// Whether the spell has bargain.
    pub fn bargain(&self) -> bool {
        self.additional_costs.contains(&AdditionalCost::Bargain)
    }

    /// The sneak cost (CR 702.190a), paid rather than the mana cost.
    pub fn sneak_cost(&self) -> Option<&ManaCost> {
        self.alternative_costs.iter().find_map(|cost| match cost {
            AlternativeCost::Sneak(cost) => Some(cost),
            _ => None,
        })
    }

    /// The printed evoke cost (CR 702.74a).
    pub fn evoke_cost(&self) -> Option<&ManaCost> {
        self.alternative_costs.iter().find_map(|cost| match cost {
            AlternativeCost::Evoke(cost) => Some(cost),
            _ => None,
        })
    }

    /// The cost paid rather than the mana cost when the `keyword` text is
    /// cast (CR 702.96a, 702.148a).
    pub fn text_swap_cost(&self, keyword: TextSwap) -> Option<&ManaCost> {
        self.alternative_costs
            .iter()
            .filter_map(AlternativeCost::text_swap)
            .find_map(|(word, cost)| (word == keyword).then_some(cost))
    }

    /// The required "waterbend [cost]" additional cost, if printed, with
    /// its {X} symbols.
    pub fn required_waterbend(&self) -> Option<ManaCost> {
        self.payment_costs()
            .find(|cost| matches!(cost, PaymentCost::Waterbend { .. }))
            .and_then(PaymentCost::mana)
    }

    /// The replicate cost, paid once per announced copy.
    pub fn replicate(&self) -> Option<&ManaCost> {
        self.additional_costs.iter().find_map(|cost| match cost {
            AdditionalCost::Replicate(cost) => Some(cost),
            _ => None,
        })
    }

    pub fn payment_costs(&self) -> impl Iterator<Item = &PaymentCost> {
        self.additional_costs.iter().filter_map(|cost| match cost {
            AdditionalCost::Pay(cost) => Some(cost),
            _ => None,
        })
    }

    pub fn play_permissions(&self) -> impl Iterator<Item = &StaticPlay> {
        self.statics
            .iter()
            .filter_map(StaticAbility::play_permission)
    }

    /// The front-face permission to cast the back face (CR 712.8a, 712.8b): a modal
    /// back face, or a transforming back face cast with disturb.
    pub fn casts_back_face(&self) -> bool {
        self.modal_back
            || self.play_permissions().any(|play| {
                matches!(play.from, PlayScope::ThisCard(_))
                    && play.terms.face == PlayFace::TransformedBack
            })
    }

    /// The morph cost (CR 702.37a): the card may be cast face down, and the
    /// permanent turned face up for this cost.
    pub fn morph(&self) -> Option<&ManaCost> {
        self.statics.iter().find_map(|ability| match ability {
            StaticAbility::Morph(cost) => Some(cost),
            _ => None,
        })
    }

    /// What a face-down spell or permanent shows: a 2/2 creature with no
    /// name, mana cost, subtypes, colors or abilities (CR 708.2a).
    pub fn face_down() -> &'static Arc<Self> {
        static FACE_DOWN: std::sync::LazyLock<Arc<PrintedCharacteristics>> =
            std::sync::LazyLock::new(|| {
                Arc::new(PrintedCharacteristics {
                    types: CardTypes::new([CardType::Creature]),
                    power: Some(2),
                    toughness: Some(2),
                    ..Default::default()
                })
            });
        &FACE_DOWN
    }

    /// The printed suspend ability: its time counters and cost (CR 702.62a).
    pub fn suspend(&self) -> Option<(u8, &ManaCost)> {
        self.statics.iter().find_map(|ability| match ability {
            StaticAbility::Suspend { time, cost } => Some((*time, cost)),
            _ => None,
        })
    }

    pub fn foretell(&self) -> Option<&ManaCost> {
        self.statics.iter().find_map(|ability| match ability {
            StaticAbility::Foretell(cost) => Some(cost),
            _ => None,
        })
    }

    pub fn flash_if(&self) -> Option<&Condition> {
        self.statics.iter().find_map(|ability| match ability {
            StaticAbility::FlashIf(condition) => Some(condition),
            _ => None,
        })
    }

    #[inline]
    pub fn ward(&self) -> Option<&PaymentCost> {
        self.statics.iter().find_map(|ability| match ability {
            StaticAbility::Ward(cost) => Some(cost),
            _ => None,
        })
    }

    /// Characteristic-defining base power and/or toughness (CR 604.3).
    pub fn pt_cda(&self) -> Option<(Option<&EffectValue>, Option<&EffectValue>)> {
        self.statics.iter().find_map(|ability| match ability {
            StaticAbility::Continuous(effect) if effect.characteristic_defining => {
                effect.modifications.iter().find_map(|m| match m {
                    crate::effect::Modification::SetBasePt { power, toughness } => {
                        Some((power.as_ref(), toughness.as_ref()))
                    }
                    _ => None,
                })
            }
            _ => None,
        })
    }

    /// The activated abilities this grants the creature it is attached to,
    /// in printed order; `AttachedGrant::index` indexes this sequence.
    pub fn attached_grants(&self) -> impl Iterator<Item = &ActivatedAbilityDefinition> {
        self.statics.iter().filter_map(|ability| match ability {
            StaticAbility::AttachedHas(granted) => Some(granted),
            _ => None,
        })
    }

    /// Bitmask of `Color::bit` for this face's printed colors (CR 202.2),
    /// allocation-free for targeting and protection checks.
    #[inline]
    pub fn color_bits(&self) -> u8 {
        if let Some(colors) = &self.color_override {
            return Color::bits(colors);
        }
        self.mana_cost.as_ref().map_or(0, ManaCost::color_bits)
    }

    pub fn colors(&self) -> Colors {
        if let Some(colors) = &self.color_override {
            return colors.clone();
        }
        self.mana_cost
            .as_ref()
            .map(|m| m.colors())
            .unwrap_or_default()
    }

    /// Whether this card has a `keyword` ability that plays it.
    pub fn has_play_keyword(&self, keyword: PlayKeyword) -> bool {
        self.play_permissions().any(|play| {
            matches!(play.from, PlayScope::ThisCard(_)) && play.keyword == Some(keyword)
        })
    }

    pub fn has_abilities(&self) -> bool {
        let Self {
            loyalty: _,
            modal_back: _,
            inset: _,
            name: _,
            mana_cost: _,
            types: _,
            supertypes: _,
            subtypes: _,
            abilities,
            statics,
            mana_abilities,
            triggered_mana_abilities,
            activated_abilities,
            spell_effects,
            alternative_costs: _,
            additional_costs: _,
            mana_assists: _,
            keywords,
            color_override: _,
            replacement_effects,
            text_box: _,
            power: _,
            toughness: _,
        } = self;
        *keywords != Keywords::default()
            || !abilities.is_empty()
            || !statics.is_empty()
            || !mana_abilities.is_empty()
            || !triggered_mana_abilities.is_empty()
            || !activated_abilities.is_empty()
            || !spell_effects.is_empty()
            || !replacement_effects.is_empty()
    }
}

pub fn basic_land(name: &str, color: Color) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.to_string(),
        types: CardTypes::new([CardType::Land]),
        supertypes: vec!["basic".to_string()],
        subtypes: vec![name.to_string()],
        abilities: vec![],
        mana_abilities: vec![ManaAbility {
            mana: Mana::single(color),
        }],
        text_box: format!("{{T}}: Add {{{}}}.", color.symbol()).into(),
        ..Default::default()
    }
}

#[cfg(test)]
#[test]
fn plain_mana_tap_requires_only_a_tap_and_unrestricted_fixed_mana() {
    use crate::mana::ManaRestriction;

    let plain = |effect| ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![effect],
        ..Default::default()
    };
    for output in ["R", "C", "CC"].map(Mana::parse) {
        assert_eq!(
            plain(Effect::add_mana(output.clone())).plain_mana_tap(),
            Some(&output)
        );
    }

    let red = plain(Effect::add_mana(Mana::parse("R")));
    for ability in [
        plain(Effect::mana_choice(["R", "G"].map(Mana::parse))),
        plain(Effect::add_mana(Mana::restricted_to(
            ManaRestriction::only(["Ally"], []),
            [0, 0, 0, 0, 1, 0],
        ))),
        plain(Effect::draw_cards(EffectValue::Fixed(1))),
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("1"),
            ..red.clone()
        },
        ActivatedAbilityDefinition {
            restrictions: ActivationRestrictions {
                condition: Some(Box::new(Condition::UnspentManaAtLeast { count: 1 })),
                ..Default::default()
            },
            ..red.clone()
        },
        ActivatedAbilityDefinition { modal: true, ..red },
    ] {
        assert_eq!(ability.plain_mana_tap(), None);
    }
}

#[cfg(test)]
mod keyword_tests {
    use super::{Keyword, KeywordBits, Keywords};

    #[test]
    fn keyword_storage_keeps_word_boundaries_independent() {
        // Ordinals exercise the production storage without declaring fictional
        // supported mechanics. Cover both sides of two word boundaries.
        let mut original = KeywordBits::<3>::default();
        let present = [0, 63, 64, 65, 127, 128, 191];
        for &index in present.iter().rev() {
            original.insert(index);
            original.insert(index);
        }
        for index in 0..192 {
            assert_eq!(original.has(index), present.contains(&index), "{index}");
        }

        // Keywords is Copy: a fork owns its words, including all later words.
        let mut fork = original;
        fork.insert(129);
        let mut removed = KeywordBits::default();
        for index in [0, 64, 128, 190] {
            removed.insert(index);
        }
        fork = fork.without(removed);
        let remaining = [63, 65, 127, 129, 191];
        let reunited = fork.union(removed);
        for index in 0..192 {
            assert_eq!(fork.has(index), remaining.contains(&index), "{index}");
            assert_eq!(original.has(index), present.contains(&index), "{index}");
            assert_eq!(
                reunited.has(index),
                present.contains(&index) || [129, 190].contains(&index),
                "{index}"
            );
        }
        assert!(original.without(original) == KeywordBits::default());
        assert!(original.union(original) == original);
    }

    #[test]
    fn keyword_sets_preserve_membership_order_and_copy_independence() {
        let original = Keywords::of(&[Keyword::Indestructible, Keyword::Flying, Keyword::Flying]);
        let mut fork = original;
        fork.insert(Keyword::Haste);
        fork = fork.without(Keywords::of(&[Keyword::Flying, Keyword::Reach]));
        assert_eq!(original.names(), ["flying", "indestructible"]);
        assert_eq!(fork.names(), ["haste", "indestructible"]);
        assert_eq!(
            fork.union(original).names(),
            ["flying", "haste", "indestructible"]
        );
        let all = Keywords::of(&Keyword::ALL);
        for keyword in Keyword::ALL {
            assert_eq!(
                serde_json::to_value(keyword).unwrap(),
                keyword.name(),
                "serde and the declared name agree"
            );
            assert_eq!(Keyword::named(keyword.name()), Some(keyword));
            assert!(all.has(keyword));
            assert!(!Keywords::default().has(keyword));
        }
    }
}

fn is_one_multiplier(multiplier: &i32) -> bool {
    *multiplier == 1
}

impl crate::walk::Walk for Keywords {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
        for keyword in self.iter() {
            keyword.walk(v);
        }
    }
}
