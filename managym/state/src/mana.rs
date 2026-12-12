// mana.rs
// Mana costs, pooled classes and exact unit spending. SpendingContext checks
// restrictions; ManaPool keeps, unit for unit, which object produced a
// player's mana, so the receipt of a later payment (`payment`) can name it.

use std::{collections::BTreeSet, sync::Arc};

use crate::{
    card::{CardType, CardTypes, Keyword, PrintedCharacteristics},
    game_object::ObjectKind,
    payment::{ManaOrigin, SpentMana},
    predicate::CardPredicate,
    zone::ZoneType,
};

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
)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Blue = 1,
    Black = 2,
    Red = 3,
    Green = 4,
    Colorless = 5,
    Generic = 6,
}

impl Color {
    pub const COLORS: [Color; 5] = [Self::White, Self::Blue, Self::Black, Self::Red, Self::Green];
    pub const MANA_TYPES: [Color; 6] = [
        Self::White,
        Self::Blue,
        Self::Black,
        Self::Red,
        Self::Green,
        Self::Colorless,
    ];

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    #[inline]
    pub fn bits(colors: &Colors) -> u8 {
        colors.iter().fold(0u8, |mask, &color| mask | color.bit())
    }

    #[inline]
    pub const fn from_index(index: u8) -> Self {
        match index {
            0 => Self::White,
            1 => Self::Blue,
            2 => Self::Black,
            3 => Self::Red,
            4 => Self::Green,
            5 => Self::Colorless,
            _ => Self::Generic,
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            Color::White => "W",
            Color::Blue => "U",
            Color::Black => "B",
            Color::Red => "R",
            Color::Green => "G",
            Color::Colorless => "C",
            Color::Generic => "*",
        }
    }
}

/// Six-bit set of mana types (W, U, B, R, G, C — bits 0..6, matching `Mana.mana`).
/// Unifies single-colored, hybrid, and generic pip masks without heap work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ManaTypeSet(u8);

impl ManaTypeSet {
    pub const EMPTY: Self = Self(0);
    pub const ANY: Self = Self(0b0011_1111);

    #[inline]
    pub const fn bit(index: usize) -> Self {
        debug_assert!(index < 6);
        Self(1_u8 << index)
    }

    #[inline]
    pub const fn of(color: Color) -> Self {
        let index = color as usize;
        if index < 6 {
            Self(1_u8 << index)
        } else {
            Self::ANY
        }
    }

    #[inline]
    pub const fn hybrid(pair: [Color; 2]) -> Self {
        Self(Self::of(pair[0]).0 | Self::of(pair[1]).0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub const fn contains(self, index: usize) -> bool {
        index < 6 && (self.0 & (1_u8 << index)) != 0
    }

    #[inline]
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn is_subset_of(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// Iterate set mana-type indices (`0..6`) in ascending W/U/B/R/G/C order.
    #[inline]
    pub fn iter(self) -> impl Iterator<Item = usize> {
        let mut bits = self.0;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let index = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(index)
        })
    }

    /// Iterate non-empty subsets of `self`, largest first.
    #[inline]
    pub fn nonempty_subsets(self) -> impl Iterator<Item = Self> {
        let mask = self.0;
        let mut sub = mask;
        std::iter::from_fn(move || {
            if sub == 0 {
                return None;
            }
            let out = Self(sub);
            sub = (sub - 1) & mask;
            Some(out)
        })
    }
}

pub type Colors = BTreeSet<Color>;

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
pub enum CreatureManaPurpose {
    Cast,
    Activate,
    /// "Cast a spell of the chosen type" (CR 106.6), creature or not.
    CastSpell,
    /// "Activate an ability of a source of the chosen type", creature or not.
    ActivateSource,
}

/// One purpose mana may be spent on (CR 106.6), as a restriction names it.
/// Subtypes are printed names from any vocabulary; none is privileged.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum SpendPredicate {
    /// Casting a matching spell.
    Spell(CardPredicate),
    /// Activating an ability of a matching source, optionally only equip (CR 702.6a).
    Activated {
        #[serde(skip_serializing_if = "CardPredicate::is_default")]
        source: CardPredicate,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        equip: bool,
        /// The source is named as a permanent ("abilities of artifacts",
        /// CR 109.2), not as a "source" that may be in any zone (CR 109.2c).
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        permanent: bool,
    },
}

impl SpendPredicate {
    pub fn activated(source: CardPredicate) -> Self {
        assert!(
            source.only_types_subtypes_and_colors(),
            "activation spending predicates can only read card types, subtypes and colors"
        );
        Self::Activated {
            source,
            equip: false,
            permanent: false,
        }
    }

    pub fn equip() -> Self {
        Self::Activated {
            source: CardPredicate::default(),
            equip: true,
            permanent: false,
        }
    }

    pub fn matches(&self, context: &SpendingContext) -> bool {
        match (self, context) {
            (
                Self::Spell(predicate),
                SpendingContext::Cast {
                    spell,
                    x,
                    added_colors,
                    ..
                },
            ) => spell.matches(predicate, *x, *added_colors),
            (
                Self::Activated {
                    source,
                    equip,
                    permanent,
                },
                SpendingContext::Activate {
                    zone,
                    source: object,
                    equip: is_equip,
                },
            ) => {
                (!equip || *is_equip)
                    && (!permanent || *zone == ZoneType::Battlefield)
                    && object.matches_predicate(source)
            }
            _ => false,
        }
    }
}

/// Sorted, deduplicated spending predicates with a precomputed hash digest,
/// shared across cloned pools and payment-search states.
#[derive(Clone, Debug)]
pub struct SpendPredicates(Arc<SpendPredicatesInner>);

#[derive(Debug)]
struct SpendPredicatesInner {
    predicates: BTreeSet<SpendPredicate>,
    digest: u64,
}

impl SpendPredicates {
    pub fn new(predicates: BTreeSet<SpendPredicate>) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        predicates.hash(&mut hasher);
        Self(Arc::new(SpendPredicatesInner {
            predicates,
            digest: hasher.finish(),
        }))
    }

    pub fn from_subtypes<'a>(
        spell_subtypes: impl IntoIterator<Item = &'a str>,
        ability_source_subtypes: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let predicates = spell_subtypes
            .into_iter()
            .map(|name| SpendPredicate::Spell(CardPredicate::subtype(name)))
            .chain(
                ability_source_subtypes
                    .into_iter()
                    .map(|name| SpendPredicate::activated(CardPredicate::subtype(name))),
            )
            .collect();
        Self::new(predicates)
    }

    pub fn iter(&self) -> std::collections::btree_set::Iter<'_, SpendPredicate> {
        self.0.predicates.iter()
    }

    pub fn len(&self) -> usize {
        self.0.predicates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.predicates.is_empty()
    }
}

impl PartialEq for SpendPredicates {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.digest == other.0.digest && self.0.predicates == other.0.predicates)
    }
}

impl Eq for SpendPredicates {}

impl PartialOrd for SpendPredicates {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SpendPredicates {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if Arc::ptr_eq(&self.0, &other.0) {
            std::cmp::Ordering::Equal
        } else {
            self.0.predicates.cmp(&other.0.predicates)
        }
    }
}

impl std::hash::Hash for SpendPredicates {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.digest);
    }
}

impl serde::Serialize for SpendPredicates {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.predicates.serialize(serializer)
    }
}

/// The spending restriction that mana keeps until it is spent or lost
/// (CR 106.6). A [`ManaClass`] can carry this restriction independently of its
/// spend effect and expiry; ordinary mana lives in [`Mana::mana`].
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum ManaRestriction {
    /// Spend only on a purpose matching one of these ("spend this mana only
    /// to cast a Lesson spell"). Resolving costs match none of them.
    Only(SpendPredicates),
    /// Spend on anything but casting a nonartifact spell (Powerstone),
    /// resolving costs included.
    ExceptNonartifactSpells,
    /// Spend on anything but casting a spell from its caster's hand
    /// (Heartwood Crafter), resolving costs included.
    ExceptSpellsFromHand,
    /// Spend only to cast spells from one zone ("only to cast spells from
    /// exile", Interdimensional Web Watch).
    OnlySpellsFrom(ZoneType),
    /// Spend only to cast a spell from anywhere other than its caster's hand
    /// (Mm'menon). Unlike `ExceptSpellsFromHand` it pays for nothing else.
    OnlySpellsOutsideHand,
}

impl ManaRestriction {
    /// Spend only on one of `predicates`.
    pub fn only_predicates(predicates: BTreeSet<SpendPredicate>) -> Self {
        Self::Only(SpendPredicates::new(predicates))
    }

    /// Spend only to cast spells with `spell_subtypes` or to activate
    /// abilities of sources with `ability_source_subtypes`.
    pub fn only<'a>(
        spell_subtypes: impl IntoIterator<Item = &'a str>,
        ability_source_subtypes: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let predicates = SpendPredicates::from_subtypes(spell_subtypes, ability_source_subtypes);
        assert!(!predicates.is_empty(), "a restriction names a purpose");
        Self::Only(predicates)
    }

    /// Spend only to cast spells with one of these subtypes.
    pub fn spell<'a>(subtypes: impl IntoIterator<Item = &'a str>) -> Self {
        Self::only(subtypes, [])
    }

    /// Whether mana with this restriction may pay a cost spent in `context`.
    pub fn allows(&self, context: &SpendingContext) -> bool {
        match self {
            Self::Only(predicates) => predicates.iter().any(|p| p.matches(context)),
            Self::ExceptNonartifactSpells => !matches!(
                context,
                SpendingContext::Cast { spell, .. } if !spell.0.types.is_artifact()
            ),
            Self::OnlySpellsFrom(zone) => {
                matches!(context, SpendingContext::Cast { from, .. } if *from == Some(*zone))
            }
            Self::OnlySpellsOutsideHand => {
                matches!(context, SpendingContext::Cast { from, .. } if *from != Some(ZoneType::Hand))
            }
            Self::ExceptSpellsFromHand => !matches!(
                context,
                SpendingContext::Cast {
                    from: Some(ZoneType::Hand),
                    ..
                }
            ),
        }
    }

    /// The subtypes a spell may have to be cast with this mana, sorted.
    pub fn spell_subtypes(&self) -> impl Iterator<Item = &str> {
        self.predicates().filter_map(|predicate| match predicate {
            SpendPredicate::Spell(predicate) => predicate.sole_subtype(),
            _ => None,
        })
    }

    /// The subtypes a source may have for this mana to activate its
    /// abilities, sorted.
    pub fn source_subtypes(&self) -> impl Iterator<Item = &str> {
        self.predicates().filter_map(|predicate| match predicate {
            SpendPredicate::Activated {
                source,
                equip: false,
                permanent: false,
            } => source.sole_subtype(),
            _ => None,
        })
    }

    fn predicates(&self) -> impl Iterator<Item = &SpendPredicate> {
        match self {
            Self::Only(predicates) => Some(predicates.iter()),
            Self::ExceptNonartifactSpells
            | Self::ExceptSpellsFromHand
            | Self::OnlySpellsFrom(_)
            | Self::OnlySpellsOutsideHand => None,
        }
        .into_iter()
        .flatten()
    }

    /// "Lesson or Shrine spells", "Ally spells or abilities of Ally sources",
    /// "anything but nonartifact spells", "anything but spells from hand".
    pub fn describe(&self) -> String {
        match self {
            Self::ExceptNonartifactSpells => return "anything but nonartifact spells".into(),
            Self::ExceptSpellsFromHand => return "anything but spells from hand".into(),
            Self::OnlySpellsOutsideHand => {
                return "spells cast from anywhere other than hand".into()
            }
            Self::OnlySpellsFrom(zone) => {
                return format!("spells cast from {}", format!("{zone:?}").to_lowercase());
            }
            Self::Only(_) => {}
        }
        let mut parts = Vec::new();
        let spells = self.spell_subtypes().collect::<Vec<_>>();
        if !spells.is_empty() {
            parts.push(format!("{} spells", spells.join(" or ")));
        }
        let sources = self.source_subtypes().collect::<Vec<_>>();
        if !sources.is_empty() {
            parts.push(format!("abilities of {} sources", sources.join(" or ")));
        }
        // The noun a restriction names, with its adjectives; `plural` is for
        // permanents named without "sources" ("abilities of artifacts").
        let subject = |predicate: &CardPredicate, plural: bool| {
            let mut words = Vec::new();
            if predicate.none_of == CardPredicate::colorless().none_of {
                words.push("colorless".to_string());
            }
            if let Some(supertype) = &predicate.supertype {
                words.push(supertype.to_string());
            }
            words.extend(predicate.subtype.clone());
            let mut kinds: Vec<_> = predicate
                .card_type
                .iter()
                .chain(&predicate.card_types_any)
                .map(|kind| format!("{kind:?}").to_lowercase())
                .collect();
            if plural {
                kinds.iter_mut().for_each(|kind| kind.push('s'));
            }
            if !kinds.is_empty() {
                words.push(kinds.join(" or "));
            }
            if words.is_empty() {
                words.push("matching".into());
            }
            words.join(" ")
        };
        for purpose in self.predicates() {
            let part = match purpose {
                SpendPredicate::Spell(predicate) if *predicate == CardPredicate::noncreature() => {
                    "noncreature spells".into()
                }
                SpendPredicate::Spell(predicate) if predicate.sole_subtype().is_none() => {
                    format!("{} spells", subject(predicate, false))
                }
                SpendPredicate::Activated {
                    source,
                    equip: true,
                    ..
                } if source.is_default() => "equip abilities".into(),
                SpendPredicate::Activated {
                    source,
                    equip: true,
                    ..
                } => {
                    format!("equip abilities of {} sources", subject(source, false))
                }
                SpendPredicate::Activated {
                    source,
                    equip: false,
                    permanent: true,
                } => {
                    format!("abilities of {}", subject(source, true))
                }
                SpendPredicate::Activated {
                    source,
                    equip: false,
                    ..
                } if source.is_default() => "activated abilities".into(),
                SpendPredicate::Activated {
                    source,
                    equip: false,
                    ..
                } if source.sole_subtype().is_none() => {
                    format!("abilities of {} sources", subject(source, false))
                }
                _ => continue,
            };
            parts.push(part);
        }
        if parts.is_empty() {
            return "no eligible purpose".into();
        }
        parts.join(" or ")
    }
}

/// What spending one mana does beyond paying (CR 106.6): the rider a mana
/// ability attaches to the mana it produces.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(tag = "spend")]
pub enum SpendEffect {
    /// "If that mana is spent to cast a non-[subtype] creature spell, that
    /// creature enters with an additional +1/+1 counter on it" (Animal
    /// Attendant). One counter for each such mana spent.
    CreatureEntersWithPlusOneCounter { without_subtype: String },
    /// "If that mana is spent on a [spell], it gains [keyword] until end of
    /// turn" (Carnelian Orb of Dragonkind). The permanent the spell becomes
    /// keeps the keyword for the turn.
    SpellGainsKeyword {
        spell: Arc<CardPredicate>,
        keyword: Keyword,
    },
    /// "When that mana is spent to cast a [spell], copy that spell and you
    /// may choose new targets for the copy" (Pyromancer's Goggles): a
    /// triggered ability of the object that produced the mana, one for each
    /// such unit spent.
    CopySpell { spell: Arc<CardPredicate> },
}

impl SpendEffect {
    /// Whether spending this mana in `context` has its effect.
    pub fn applies(&self, context: &SpendingContext) -> bool {
        let SpendingContext::Cast {
            spell,
            x,
            added_colors,
            ..
        } = context
        else {
            return false;
        };
        match self {
            Self::CreatureEntersWithPlusOneCounter { without_subtype } => {
                spell.0.types.is_creature() && !spell.0.has_subtype(without_subtype)
            }
            Self::SpellGainsKeyword {
                spell: predicate, ..
            }
            | Self::CopySpell { spell: predicate } => spell.matches(predicate, *x, *added_colors),
        }
    }
}

/// When unspent mana of a class empties from its pool (CR 106.4).
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub enum ManaExpiry {
    #[default]
    Step,
    EndOfCombat,
    EndOfTurn,
}

impl ManaExpiry {
    pub fn is_step(&self) -> bool {
        *self == Self::Step
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::EndOfCombat => "end_of_combat",
            Self::EndOfTurn => "end_of_turn",
        }
    }
}

/// Every rule-visible property that tells pooled mana apart from ordinary
/// mana of its type: a spending restriction, a spend effect, and expiry
/// duration in the combined pool. Mana merges only within one class; its
/// units are indistinguishable.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub struct ManaClass {
    /// Non-step expiry remains distinct during payment search.
    #[serde(skip_serializing_if = "ManaExpiry::is_step")]
    pub expiry: ManaExpiry,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restriction: Option<ManaRestriction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effect: Option<SpendEffect>,
}

/// Where the automatic payer spends a pooled unit among those that can pay
/// the same pip, lowest first: mana that only some costs can use (narrowest
/// first) or whose rider applies to this cost, then ordinary mana, and last
/// mana whose rider this cost would waste.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SpendOrder {
    /// The value counts the purposes a restriction allows; mana restricted
    /// some other way, or unrestricted with a rider that applies, is widest.
    Specific(usize),
    Ordinary,
    WastedRider,
}

impl From<ManaRestriction> for ManaClass {
    fn from(restriction: ManaRestriction) -> Self {
        Self {
            expiry: ManaExpiry::Step,
            restriction: Some(restriction),
            effect: None,
        }
    }
}

impl From<SpendEffect> for ManaClass {
    fn from(effect: SpendEffect) -> Self {
        Self {
            expiry: ManaExpiry::Step,
            restriction: None,
            effect: Some(effect),
        }
    }
}

impl From<ManaExpiry> for ManaClass {
    fn from(expiry: ManaExpiry) -> Self {
        Self {
            expiry,
            restriction: None,
            effect: None,
        }
    }
}

impl ManaClass {
    /// Whether mana of this class may pay a cost spent in `context`.
    pub fn allows(&self, context: &SpendingContext) -> bool {
        self.restriction
            .as_ref()
            .is_none_or(|restriction| restriction.allows(context))
    }

    /// This class's place in the automatic payer's order for a cost spent
    /// in `context`. Non-step expiry has no place of its own.
    pub fn spend_order(&self, context: &SpendingContext) -> SpendOrder {
        if self
            .effect
            .as_ref()
            .is_some_and(|effect| !effect.applies(context))
        {
            return SpendOrder::WastedRider;
        }
        match (&self.restriction, &self.effect) {
            (Some(ManaRestriction::Only(purposes)), _) => SpendOrder::Specific(purposes.len()),
            // Exclusions and spend effects come after every narrower class.
            (Some(_), _) | (None, Some(_)) => SpendOrder::Specific(usize::MAX),
            (None, None) => SpendOrder::Ordinary,
        }
    }
}

/// An activation's source as its cost is priced: the card types and
/// subtypes the activation predicates read. A snapshot shared by the cost's
/// clones, witnesses and forks; it never follows the live object.
#[derive(Clone, Debug, serde::Serialize, crate::walk::Walk)]
pub struct SpendingObject {
    pub types: CardTypes,
    /// Sorted and deduplicated.
    pub subtypes: Vec<String>,
    /// It has all creature types (CR 205.3m) beyond those listed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub all_creature_types: bool,
    /// Its colors as [`Color::bit`]s. Like a [`SpellSnapshot`], the
    /// serialized form names only types.
    #[serde(skip)]
    pub colors: u8,
    /// A hash of the characteristics, computed once: payment search hashes costs in
    /// every visited state.
    #[serde(skip)]
    digest: u64,
}

impl PartialEq for SpendingObject {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest
            && self.types == other.types
            && self.all_creature_types == other.all_creature_types
            && self.colors == other.colors
            && self.subtypes == other.subtypes
    }
}

impl Eq for SpendingObject {}

impl std::hash::Hash for SpendingObject {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.digest);
    }
}

impl SpendingObject {
    pub fn new<'a>(
        subtypes: impl IntoIterator<Item = &'a str>,
        all_creature_types: bool,
        types: &CardTypes,
        colors: u8,
    ) -> Arc<Self> {
        use std::hash::{Hash, Hasher};
        let mut subtypes = subtypes.into_iter().map(String::from).collect::<Vec<_>>();
        subtypes.sort_unstable();
        subtypes.dedup();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        subtypes.hash(&mut hasher);
        all_creature_types.hash(&mut hasher);
        types.types.hash(&mut hasher);
        colors.hash(&mut hasher);
        Arc::new(Self {
            types: *types,
            subtypes,
            all_creature_types,
            colors,
            digest: hasher.finish(),
        })
    }

    fn has_subtype(&self, name: &str) -> bool {
        self.subtypes
            .binary_search_by(|subtype| subtype.as_str().cmp(name))
            .is_ok()
            || (self.all_creature_types && crate::subtype::is_creature_type(name))
    }

    fn matches_predicate(&self, predicate: &CardPredicate) -> bool {
        predicate.matches(None, |p| {
            p.matches_card_types(|kind| self.types.types.contains(&kind))
                && p.matches_subtypes(|subtype| self.has_subtype(subtype))
                && (p.colors_any.is_empty()
                    || p.colors_any
                        .iter()
                        .any(|color| self.colors & color.bit() != 0))
        })
    }

    /// Whether this snapshot names exactly these subtypes (in any order, with
    /// repeats), so a rebuilt view can keep sharing it without allocating.
    pub fn describes(
        &self,
        subtypes: &[String],
        all_creature_types: bool,
        types: &CardTypes,
        colors: u8,
    ) -> bool {
        let distinct = subtypes
            .iter()
            .enumerate()
            .filter(|(i, name)| !subtypes[..*i].contains(name))
            .count();
        *types == self.types
            && all_creature_types == self.all_creature_types
            && colors == self.colors
            && distinct == self.subtypes.len()
            && subtypes
                .iter()
                .all(|name| self.subtypes.binary_search(name).is_ok())
    }
}

/// A spell as announced (CR 601.2): its own definition, shared rather than
/// copied. A card's definition is copy-on-write, so this never follows later
/// changes. Equal only to itself, which keeps pricing allocation-free;
/// distinct snapshots of equal characteristics are different purposes, never
/// a different restriction outcome.
#[derive(Clone, Debug)]
pub struct SpellSnapshot(pub Arc<PrintedCharacteristics>);

impl PartialEq for SpellSnapshot {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for SpellSnapshot {}

impl SpellSnapshot {
    /// Match the spell on the stack, where its announced X counts toward its
    /// mana value (CR 202.3e).
    fn matches(&self, predicate: &CardPredicate, x: u8, added_colors: u8) -> bool {
        let spell = &*self.0;
        predicate.matches_printing_with_source(
            spell,
            ObjectKind::Card,
            spell
                .mana_cost
                .as_ref()
                .map_or(0, |cost| cost.mana_value_at(x)),
            (spell.power.unwrap_or(0), spell.toughness.unwrap_or(0)),
            None,
            false,
            None,
            added_colors,
        )
    }
}

impl std::hash::Hash for SpellSnapshot {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(Arc::as_ptr(&self.0), state);
    }
}

impl serde::Serialize for SpellSnapshot {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let all = self.0.has_all_creature_types();
        let mut out = serializer.serialize_struct("SpellSnapshot", 2 + usize::from(all))?;
        out.serialize_field("subtypes", &self.0.subtypes)?;
        out.serialize_field("types", &self.0.types)?;
        if all {
            out.serialize_field("all_creature_types", &true)?;
        }
        out.end()
    }
}

/// Why a cost is paid (CR 106.6): casting an announced spell, activating an
/// ability of a source in a zone, or a cost an effect asks for while it
/// resolves, which no casting or activation restriction admits.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
pub enum SpendingContext {
    #[default]
    Resolving,
    /// Casting `spell` from the zone it is cast from (CR 601.2a: before
    /// it moves to the stack).
    Cast {
        spell: SpellSnapshot,
        /// `None` from outside the game (CR 400.11).
        from: Option<ZoneType>,
        /// The announced value of X. The cost's own symbols already show it.
        #[serde(skip)]
        x: u8,
        /// Colors a global color addition gives every spell (Painter's
        /// Servant, CR 613.1e).
        #[serde(skip)]
        added_colors: u8,
    },
    Activate {
        zone: ZoneType,
        source: Arc<SpendingObject>,
        /// The ability is an equip ability (CR 702.6a).
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        equip: bool,
    },
}

impl SpendingContext {
    /// Casting a spell with these subtypes and card types from hand.
    pub fn cast<'a>(
        subtypes: impl IntoIterator<Item = &'a str>,
        types: impl IntoIterator<Item = CardType>,
    ) -> Self {
        Self::Cast {
            spell: SpellSnapshot(Arc::new(PrintedCharacteristics {
                subtypes: subtypes.into_iter().map(String::from).collect(),
                types: crate::card::CardTypes::new(types),
                ..Default::default()
            })),
            from: Some(ZoneType::Hand),
            x: 0,
            added_colors: 0,
        }
    }

    /// Activating an ability of a battlefield source with these subtypes.
    pub fn ability<'a>(subtypes: impl IntoIterator<Item = &'a str>) -> Self {
        Self::Activate {
            zone: ZoneType::Battlefield,
            source: SpendingObject::new(subtypes, false, &CardTypes::default(), 0),
            equip: false,
        }
    }

    pub fn is_resolving(&self) -> bool {
        matches!(self, Self::Resolving)
    }
}

/// How freely a permission lets mana be spent on a cost (CR 609.4b).
/// Ordered by freedom: any type also lets every color through.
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
pub enum ManaSpending {
    /// "As though it were mana of any color": colored symbols take any mana;
    /// {C} still takes only colorless.
    AnyColor,
    /// "As though it were mana of any type" / "mana of any type can be
    /// spent": every symbol takes any mana.
    AnyType,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
pub struct ManaCost {
    /// The payment's purpose, which decides the restricted mana it may use:
    /// set for a cast spell or an activation, never for resolving effects.
    #[serde(skip_serializing_if = "SpendingContext::is_resolving")]
    pub purpose: SpendingContext,
    pub cost: [u8; 7],
    /// The total of these symbols. It is the object's mana value (CR 202.3)
    /// only for a printed mana cost, not for an adjusted or resolving cost.
    pub mana_value: u8,
    /// Each two-color hybrid pip is paid with exactly one of its colors.
    /// Omission keeps frozen ordinary-cost manifests byte-for-byte stable.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hybrid: Vec<[Color; 2]>,
    /// Each {2/color} symbol has mana value two, regardless of the announcement.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub monocolored_hybrid: Option<Arc<Vec<Color>>>,
    /// Number of {X} symbols. X is 0 outside the stack (CR 202.3e), so it
    /// adds nothing to `mana_value` until [`ManaCost::with_x`] fixes it.
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub x: u8,
    /// W/U/B/R/G pips payable with their color or two life.
    #[serde(skip_serializing_if = "is_zero_phyrexian")]
    pub phyrexian: [u8; 5],
    /// Pips payable with any mana or two life after a spending permission.
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub phyrexian_any: u8,
}

// Keep Phyrexian pips in the alignment space beside the original nine bytes.
const _: () = assert!(
    size_of::<ManaCost>()
        == size_of::<(
            SpendingContext,
            Vec<[Color; 2]>,
            Option<Arc<Vec<Color>>>,
            [u8; 9]
        )>()
);

fn is_zero_phyrexian(pips: &[u8; 5]) -> bool {
    *pips == [0; 5]
}

impl ManaCost {
    /// Mana value on the stack, counting each printed {X} at its announced value.
    pub fn mana_value_at(&self, x: u8) -> u8 {
        self.mana_value.saturating_add(self.x.saturating_mul(x))
    }

    pub fn parse(text: &str) -> Self {
        let mut out = ManaCost::default();
        let mut chars = text.chars().peekable();

        while let Some(ch) = chars.peek().copied() {
            if ch.is_ascii_digit() {
                let mut value: u16 = 0;
                while let Some(digit) = chars.peek().copied() {
                    if !digit.is_ascii_digit() {
                        break;
                    }
                    value = value * 10 + (digit as u16 - b'0' as u16);
                    chars.next();
                }
                out.cost[Color::Generic as usize] = value.min(u8::MAX as u16) as u8;
                continue;
            }

            if ch == '{' {
                chars.next();
                let mut symbol = String::new();
                for next in chars.by_ref() {
                    if next == '}' {
                        break;
                    }
                    symbol.push(next);
                }
                if let Some((left, right)) = symbol.split_once('/') {
                    let color = |s: &str| match s {
                        "W" => Color::White,
                        "U" => Color::Blue,
                        "B" => Color::Black,
                        "R" => Color::Red,
                        "G" => Color::Green,
                        "C" => Color::Colorless,
                        _ => panic!("unsupported hybrid mana symbol: {symbol}"),
                    };
                    if right == "P" && left != "C" && left != "2" {
                        let count = &mut out.phyrexian[color(left) as usize];
                        *count = count.saturating_add(1);
                    } else if left == "2" {
                        Arc::make_mut(out.monocolored_hybrid.get_or_insert_with(Default::default))
                            .push(color(right));
                    } else {
                        out.hybrid.push([color(left), color(right)]);
                    }
                } else {
                    let part = Self::parse(&symbol);
                    for (slot, amount) in out.cost.iter_mut().zip(part.cost) {
                        *slot = slot.saturating_add(amount);
                    }
                    out.x = out.x.saturating_add(part.x);
                }
                continue;
            }

            if ch == 'X' {
                out.x += 1;
                chars.next();
                continue;
            }
            let slot = match ch {
                'W' => Color::White,
                'U' => Color::Blue,
                'B' => Color::Black,
                'R' => Color::Red,
                'G' => Color::Green,
                'C' => Color::Colorless,
                _ => panic!("invalid mana symbol: {ch}"),
            };
            out.cost[slot as usize] += 1;
            chars.next();
        }

        out.update_mana_value();
        out
    }

    /// The symbols of any of `colors` in this cost, a hybrid symbol counted
    /// once (CR 700.5).
    pub fn symbols_of(&self, colors: &Colors) -> u32 {
        let single: u32 = colors
            .iter()
            .filter(|&&color| Color::COLORS.contains(&color))
            .map(|&color| {
                u32::from(self.cost[color as usize]) + u32::from(self.phyrexian[color as usize])
            })
            .sum();
        let hybrid = self
            .hybrid
            .iter()
            .filter(|pair| pair.iter().any(|color| colors.contains(color)))
            .count();
        let monocolored = self
            .monocolored_hybrid()
            .iter()
            .filter(|color| colors.contains(color))
            .count();
        single + (hybrid + monocolored) as u32
    }

    /// Component-wise sum of two costs (base + kicker).
    pub fn plus(&self, other: &ManaCost) -> ManaCost {
        let mut out = self.clone();
        for i in 0..out.cost.len() {
            out.cost[i] = out.cost[i].saturating_add(other.cost[i]);
        }
        for (count, extra) in out.phyrexian.iter_mut().zip(other.phyrexian) {
            *count = count.saturating_add(extra);
        }
        out.phyrexian_any = out.phyrexian_any.saturating_add(other.phyrexian_any);
        out.hybrid.extend_from_slice(&other.hybrid);
        if let Some(other) = &other.monocolored_hybrid {
            if let Some(pips) = &mut out.monocolored_hybrid {
                Arc::make_mut(pips).extend_from_slice(other);
            } else {
                out.monocolored_hybrid = Some(other.clone());
            }
        }
        out.x = out.x.saturating_add(other.x);
        out.update_mana_value();
        out
    }

    pub fn monocolored_hybrid(&self) -> &[Color] {
        self.monocolored_hybrid
            .as_deref()
            .map_or(&[], Vec::as_slice)
    }

    /// The obligations for a symbol that must be fixed before pricing.
    /// Two-color symbols only need this when a colored reduction applies.
    pub fn hybrid_options(&self, index: usize, announce_pairs: bool) -> Option<[(Color, u8); 2]> {
        let index = if announce_pairs {
            if let Some(&[first, second]) = self.hybrid.get(index) {
                return Some([(first, 1), (second, 1)]);
            }
            index - self.hybrid.len()
        } else {
            index
        };
        self.monocolored_hybrid()
            .get(index)
            .map(|&color| [(color, 1), (Color::Generic, 2)])
    }

    /// Replace the announced hybrid symbols with their chosen obligations.
    pub fn with_announced_hybrid(
        mut self,
        count: usize,
        mana: [u8; 7],
        announce_pairs: bool,
    ) -> Self {
        let paired = if announce_pairs {
            count.min(self.hybrid.len())
        } else {
            0
        };
        self.hybrid.drain(..paired);
        let consumed = count - paired;
        if consumed > 0 {
            if consumed == self.monocolored_hybrid().len() {
                self.monocolored_hybrid = None;
            } else {
                Arc::make_mut(
                    self.monocolored_hybrid
                        .as_mut()
                        .expect("announced hybrid symbols"),
                )
                .drain(..consumed);
            }
        }
        for (slot, amount) in self.cost.iter_mut().zip(mana) {
            *slot = slot.saturating_add(amount);
        }
        self.update_mana_value();
        self
    }

    /// This cost less `reduction` (CR 118.7b-e): each colored symbol removes
    /// one of that color, else one generic;
    /// generic in `reduction` removes generic. A hybrid symbol removes the
    /// same hybrid pip, else both of its colors' pips, else one of them,
    /// else one generic.
    pub fn reduced_by(&self, reduction: &ManaCost) -> ManaCost {
        let mut out = self.clone();
        let generic = Color::Generic as usize;
        for (slot, &count) in reduction.cost.iter().enumerate() {
            let mut left = count;
            if slot != generic {
                let colored = out.cost[slot].min(left);
                out.cost[slot] -= colored;
                left -= colored;
            }
            out.cost[generic] = out.cost[generic].saturating_sub(left);
        }
        for pip in &reduction.hybrid {
            if let Some(at) = out.hybrid.iter().position(|p| p == pip) {
                out.hybrid.remove(at);
                continue;
            }
            let [a, b] = pip.map(|c| c as usize);
            if a != b && out.cost[a] > 0 && out.cost[b] > 0 {
                out.cost[a] -= 1;
                out.cost[b] -= 1;
                out.hybrid.push(*pip);
            } else if out.cost[a] > 0 {
                out.cost[a] -= 1;
            } else if out.cost[b] > 0 {
                out.cost[b] -= 1;
            } else {
                out.cost[generic] = out.cost[generic].saturating_sub(1);
            }
        }
        out.update_mana_value();
        out
    }

    /// Reduce the generic component by `amount`, floored at zero
    /// (affinity-style cost reduction, waterbend payments).
    pub fn reduced_generic(&self, amount: u8) -> ManaCost {
        self.with_generic(self.generic().saturating_sub(amount))
    }

    /// This cost with one pip of `color` paid some other way; `Color::Generic`
    /// is {1} (convoke, improvise, delve).
    pub fn less_pip(&self, color: Color) -> ManaCost {
        let mut out = self.clone();
        debug_assert!(out.cost[color as usize] > 0, "the pip is owed");
        out.cost[color as usize] = out.cost[color as usize].saturating_sub(1);
        out.update_mana_value();
        out
    }

    /// This cost with one copy of the specified hybrid symbol paid.
    pub fn less_hybrid_pip(&self, pair: [Color; 2]) -> ManaCost {
        let mut out = self.clone();
        let index = out
            .hybrid
            .iter()
            .position(|&pip| pip == pair)
            .expect("hybrid pip is owed");
        out.hybrid.remove(index);
        out.update_mana_value();
        out
    }

    pub fn has_phyrexian(&self) -> bool {
        self.phyrexian_any != 0 || !is_zero_phyrexian(&self.phyrexian)
    }

    /// Remove one Phyrexian pip. `None` names a pip relaxed to any mana.
    pub fn less_phyrexian_pip(&self, color: Option<Color>) -> ManaCost {
        let mut out = self.clone();
        let count = match color {
            Some(color) => &mut out.phyrexian[color as usize],
            None => &mut out.phyrexian_any,
        };
        debug_assert!(*count > 0, "the Phyrexian pip is owed");
        *count = count.saturating_sub(1);
        out.update_mana_value();
        out
    }

    pub fn phyrexian_pips(&self) -> u8 {
        self.phyrexian
            .into_iter()
            .fold(self.phyrexian_any, u8::saturating_add)
    }

    /// What is left of this cost once one unit of `color` (W/U/B/R/G/C, as
    /// `Mana.mana` indexes it) pays a pip of it, one entry per pip it can
    /// pay, most flexible remainder first: its own colored pip, then a
    /// hybrid pip with its color, then {1}. Every unit that could pay the
    /// pip a later entry leaves could pay the one an earlier entry leaves,
    /// except between two hybrid pips, which the caller decides.
    pub fn paid_with(&self, color: u8) -> Vec<ManaCost> {
        let mut options = Vec::new();
        let kind = Color::from_index(color);
        if self.cost[color as usize] > 0 {
            options.push(self.less_pip(kind));
        }
        if self
            .phyrexian
            .get(color as usize)
            .is_some_and(|&count| count > 0)
        {
            options.push(self.less_phyrexian_pip(Some(kind)));
        }
        for (index, pip) in self.hybrid.iter().enumerate() {
            if ManaTypeSet::hybrid(*pip).contains(color as usize)
                && !self.hybrid[..index].contains(pip)
            {
                let mut out = self.clone();
                out.hybrid.remove(index);
                out.update_mana_value();
                options.push(out);
            }
        }
        if self.generic() > 0 {
            options.push(self.less_pip(Color::Generic));
        }
        if self.phyrexian_any > 0 {
            options.push(self.less_phyrexian_pip(None));
        }
        options
    }

    /// Remove the next owed pip (colored/colorless, then hybrid, then generic),
    /// returning the 6-bit mask of mana types that can pay it and the remainder.
    pub fn pop_next_pip(&self) -> Option<(ManaTypeSet, ManaCost)> {
        debug_assert!(
            self.monocolored_hybrid().is_empty(),
            "monocolored hybrid pips must be announced before payment"
        );
        let mut remaining = self.clone();
        let allowed = if let Some(pip) = remaining.cost[..6].iter().position(|n| *n > 0) {
            remaining.cost[pip] -= 1;
            ManaTypeSet::bit(pip)
        } else if let Some(pip) = remaining.phyrexian.iter().position(|n| *n > 0) {
            remaining.phyrexian[pip] -= 1;
            ManaTypeSet::bit(pip)
        } else if !remaining.hybrid.is_empty() {
            ManaTypeSet::hybrid(remaining.hybrid.remove(0))
        } else if remaining.generic() > 0 {
            remaining.cost[Color::Generic as usize] -= 1;
            ManaTypeSet::ANY
        } else if remaining.phyrexian_any > 0 {
            remaining.phyrexian_any -= 1;
            ManaTypeSet::ANY
        } else {
            return None;
        };
        remaining.update_mana_value();
        Some((allowed, remaining))
    }

    /// The pips of this cost that `rest`, a cost it was reduced to, no
    /// longer holds: what was paid between the two.
    pub fn less(&self, rest: &ManaCost) -> ManaCost {
        let mut out = ManaCost {
            purpose: self.purpose.clone(),
            ..ManaCost::default()
        };
        for (slot, (all, left)) in out.cost.iter_mut().zip(self.cost.iter().zip(rest.cost)) {
            *slot = all.saturating_sub(left);
        }
        for (slot, (all, left)) in out
            .phyrexian
            .iter_mut()
            .zip(self.phyrexian.into_iter().zip(rest.phyrexian))
        {
            *slot = all.saturating_sub(left);
        }
        out.phyrexian_any = self.phyrexian_any.saturating_sub(rest.phyrexian_any);
        let mut left = rest.hybrid.clone();
        for pip in &self.hybrid {
            match left.iter().position(|kept| kept == pip) {
                Some(index) => {
                    left.remove(index);
                }
                None => out.hybrid.push(*pip),
            }
        }
        out.update_mana_value();
        out
    }

    /// This cost with X announced as `value` (CR 601.2b): each {X} becomes
    /// `value` generic mana.
    pub fn with_x(&self, value: u8) -> ManaCost {
        let mut out = self.clone();
        out.announce_x(value);
        out
    }

    /// Replace every {X} in this payment with its announced generic amount.
    pub fn announce_x(&mut self, value: u8) {
        let generic = self.generic().saturating_add(self.x.saturating_mul(value));
        self.x = 0;
        self.set_generic(generic);
    }

    /// Preserve the spending restriction and X while allowing any mana type for every pip.
    pub fn pay_with_any_mana(self) -> Self {
        let phyrexian_any = self.phyrexian_pips();
        Self {
            purpose: self.purpose,
            x: self.x,
            phyrexian_any,
            mana_value: self.mana_value,
            cost: [
                0,
                0,
                0,
                0,
                0,
                0,
                self.mana_value.saturating_sub(phyrexian_any),
            ],
            ..Self::default()
        }
    }

    /// This cost when mana may be spent as though it were mana of any color
    /// (CR 609.4b): every colored or hybrid symbol becomes one generic, while
    /// {C} still needs colorless mana, which no color can pay. Keeps the
    /// spending restriction and X.
    pub fn pay_with_any_color(self) -> Self {
        let colored = Color::COLORS
            .iter()
            .map(|&color| self.cost[color as usize])
            .chain([
                u8::try_from(self.hybrid.len()).unwrap_or(u8::MAX),
                self.monocolored_hybrid
                    .as_ref()
                    .map_or(0, |pips| u8::try_from(pips.len()).unwrap_or(u8::MAX)),
            ])
            .fold(self.generic(), u8::saturating_add);
        let mut out = Self {
            phyrexian_any: self.phyrexian_pips(),
            purpose: self.purpose,
            x: self.x,
            ..Self::default().with_generic(colored)
        };
        out.cost[Color::Colorless as usize] = self.cost[Color::Colorless as usize];
        out.update_mana_value();
        out
    }

    /// This cost spent under `spending`.
    pub fn spent_as(self, spending: ManaSpending) -> Self {
        match spending {
            ManaSpending::AnyColor => self.pay_with_any_color(),
            ManaSpending::AnyType => self.pay_with_any_mana(),
        }
    }

    /// The generic component of the cost.
    pub fn generic(&self) -> u8 {
        self.cost[Color::Generic as usize]
    }

    /// This cost with the generic component replaced by `generic`.
    pub fn with_generic(&self, generic: u8) -> ManaCost {
        let mut out = self.clone();
        out.set_generic(generic);
        out
    }

    /// Replace the generic component and reprice the resulting cost.
    #[inline]
    pub fn set_generic(&mut self, generic: u8) {
        self.cost[Color::Generic as usize] = generic;
        self.update_mana_value();
    }

    #[inline]
    pub(crate) fn update_mana_value(&mut self) {
        // The twelve fixed pip counts fit in u16. Clamp their sum once.
        let fixed: u16 = self
            .cost
            .iter()
            .chain(&self.phyrexian)
            .map(|&count| u16::from(count))
            .sum();
        self.mana_value = u8::try_from(fixed + u16::from(self.phyrexian_any))
            .unwrap_or(u8::MAX)
            .saturating_add(u8::try_from(self.hybrid.len()).unwrap_or(u8::MAX))
            .saturating_add(
                u8::try_from(self.monocolored_hybrid().len())
                    .unwrap_or(u8::MAX)
                    .saturating_mul(2),
            );
    }

    /// Bitmask of `Color::bit` for every color in this mana cost (CR 202.2).
    #[inline]
    pub fn color_bits(&self) -> u8 {
        let mut mask = self
            .hybrid
            .iter()
            .flatten()
            .chain(self.monocolored_hybrid())
            .filter(|&&color| color != Color::Colorless)
            .fold(0u8, |mask, &color| mask | color.bit());
        for color in Color::COLORS {
            if self.cost[color as usize] > 0 || self.phyrexian[color as usize] > 0 {
                mask |= color.bit();
            }
        }
        mask
    }

    pub fn colors(&self) -> Colors {
        let bits = self.color_bits();
        [
            Color::White,
            Color::Blue,
            Color::Black,
            Color::Red,
            Color::Green,
            Color::Colorless,
            Color::Generic,
        ]
        .into_iter()
        .filter(|color| bits & color.bit() != 0)
        .collect()
    }
}

/// One class and its pooled amounts by W/U/B/R/G/C.
pub type PooledClass = (ManaClass, [u8; 6]);

#[derive(
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    crate::walk::Walk,
)]
pub struct Mana {
    pub mana: [u8; 6],
    /// Mana that keeps a spending restriction or a spend effect until spent
    /// or lost (CR 106.6), by class and color. Canonical: sorted by class, no
    /// all-zero entry, `None` when empty. Boxed so ordinary pools stay small
    /// and allocation-free when cloned.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[allow(clippy::box_collection)] // a thin pointer; `Vec` would widen every pool
    pub classes: Option<Box<Vec<PooledClass>>>,
}

/// A native spending alternative, including the cost still owed afterwards.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct ManaSpendChoice {
    pub unit: Mana,
    pub remaining: ManaCost,
}

impl Mana {
    pub fn parse(text: &str) -> Self {
        let mut out = Mana::default();
        let mut chars = text.chars().peekable();

        while let Some(ch) = chars.peek().copied() {
            if ch.is_ascii_digit() {
                let mut value: u16 = 0;
                while let Some(digit) = chars.peek().copied() {
                    if !digit.is_ascii_digit() {
                        break;
                    }
                    value = value * 10 + (digit as u16 - b'0' as u16);
                    chars.next();
                }
                out.mana[Color::Colorless as usize] += value.min(u8::MAX as u16) as u8;
                continue;
            }

            let slot = match ch {
                'W' => Color::White,
                'U' => Color::Blue,
                'B' => Color::Black,
                'R' => Color::Red,
                'G' => Color::Green,
                'C' => Color::Colorless,
                _ => panic!("invalid mana symbol: {ch}"),
            };
            out.mana[slot as usize] += 1;
            chars.next();
        }

        out
    }

    pub fn single(color: Color) -> Self {
        let mut out = Mana::default();
        if color == Color::Generic {
            return out;
        }
        out.mana[color as usize] = 1;
        out
    }

    /// Mana of `amounts` restricted to `restriction`.
    pub fn restricted_to(restriction: ManaRestriction, amounts: [u8; 6]) -> Self {
        Self::of_class(restriction.into(), amounts)
    }

    /// Mana of `amounts` in `class`.
    pub fn of_class(class: ManaClass, amounts: [u8; 6]) -> Self {
        let mut out = Mana::default();
        out.add_class(&class, amounts);
        out
    }

    /// Non-ordinary classes with their amounts by color, sorted by class.
    pub fn classes(&self) -> &[PooledClass] {
        self.classes.as_deref().map_or(&[], Vec::as_slice)
    }

    /// The largest N of any "spend this mana only to cast spells with mana
    /// value N or greater" in this mana.
    pub fn max_spell_min_mana_value(&self) -> u8 {
        self.classes()
            .iter()
            .filter_map(|(class, _)| class.restriction.as_ref())
            .flat_map(ManaRestriction::predicates)
            .filter_map(|predicate| match predicate {
                SpendPredicate::Spell(spell) => spell.min_mana_value,
                SpendPredicate::Activated { .. } => None,
            })
            .max()
            .unwrap_or(0)
    }

    pub fn amounts_by_class(&self) -> impl Iterator<Item = (Option<&ManaClass>, &[u8; 6])> {
        std::iter::once((None, &self.mana)).chain(
            self.classes()
                .iter()
                .map(|(class, amounts)| (Some(class), amounts)),
        )
    }

    /// This mana without `unit`'s own kind (its class and color): the mana
    /// that could pay in its place with different consequences, whether a
    /// rider, a restriction or the color spent and the color left over.
    pub fn other_than(&self, unit: &Mana) -> Mana {
        fn clear(pooled: &mut [u8; 6], kind: &[u8; 6]) {
            for (pooled, kind) in pooled.iter_mut().zip(kind) {
                if *kind > 0 {
                    *pooled = 0;
                }
            }
        }
        let mut out = self.clone();
        clear(&mut out.mana, &unit.mana);
        for (class, kind) in unit.classes() {
            clear(out.class_mut(class), kind);
        }
        out.prune();
        out
    }

    /// One class's amounts, by color.
    pub fn class_of(&self, class: &ManaClass) -> [u8; 6] {
        self.classes()
            .iter()
            .find(|(pooled, _)| pooled == class)
            .map_or([0; 6], |(_, amounts)| *amounts)
    }

    /// The amounts restricted to exactly `restriction` with no spend effect,
    /// by color.
    pub fn restricted_of(&self, restriction: &ManaRestriction) -> [u8; 6] {
        self.class_of(&restriction.clone().into())
    }

    /// The class's amounts, inserting a zero entry; callers prune.
    fn class_mut(&mut self, class: &ManaClass) -> &mut [u8; 6] {
        let classes = self.classes.get_or_insert_with(Default::default);
        let index = match classes.binary_search_by(|(pooled, _)| pooled.cmp(class)) {
            Ok(index) => index,
            Err(index) => {
                classes.insert(index, (class.clone(), [0; 6]));
                index
            }
        };
        &mut classes[index].1
    }

    /// Restore the canonical form after spending.
    fn prune(&mut self) {
        if let Some(classes) = &mut self.classes {
            classes.retain(|(_, amounts)| *amounts != [0; 6]);
            if classes.is_empty() {
                self.classes = None;
            }
        }
    }

    fn add_class(&mut self, class: &ManaClass, amounts: [u8; 6]) {
        if amounts == [0; 6] {
            return;
        }
        let pooled = self.class_mut(class);
        for (slot, amount) in pooled.iter_mut().zip(amounts) {
            *slot = slot.saturating_add(amount);
        }
    }

    /// All spend-restricted mana by color, whatever it may be spent on.
    pub fn restricted_colors(&self) -> [u8; 6] {
        self.class_colors(|class| class.restriction.is_some())
    }

    /// Unrestricted mana by color: ordinary mana and mana that only carries
    /// a spend effect.
    pub fn unrestricted_colors(&self) -> [u8; 6] {
        let mut out = self.class_colors(|class| class.restriction.is_none());
        for (slot, amount) in out.iter_mut().zip(self.mana) {
            *slot = slot.saturating_add(amount);
        }
        out
    }

    fn class_colors(&self, include: impl Fn(&ManaClass) -> bool) -> [u8; 6] {
        let mut out = [0_u8; 6];
        for (_, amounts) in self.classes().iter().filter(|(class, _)| include(class)) {
            for (slot, amount) in out.iter_mut().zip(amounts) {
                *slot = slot.saturating_add(*amount);
            }
        }
        out
    }

    pub fn add(&mut self, other: &Mana) {
        for i in 0..self.mana.len() {
            self.mana[i] = self.mana[i].saturating_add(other.mana[i]);
        }
        for (class, amounts) in other.classes() {
            self.add_class(class, *amounts);
        }
    }

    /// Multiply production within each class and color (CR 614.1).
    pub fn scale(&mut self, factor: u8) {
        match factor {
            0 => *self = Self::default(),
            1 => {}
            _ => {
                let scale = |amount: u8| amount.saturating_mul(factor);
                self.mana = self.mana.map(scale);
                if let Some(classes) = &mut self.classes {
                    for (_, amounts) in classes.iter_mut() {
                        *amounts = amounts.map(scale);
                    }
                }
            }
        }
    }

    /// Per class and color, the larger of the two (an optimistic bound).
    pub fn max_with(&mut self, other: &Mana) {
        for i in 0..self.mana.len() {
            self.mana[i] = self.mana[i].max(other.mana[i]);
        }
        for (class, amounts) in other.classes() {
            let pooled = self.class_mut(class);
            for (slot, amount) in pooled.iter_mut().zip(amounts) {
                *slot = (*slot).max(*amount);
            }
        }
    }

    pub fn total(&self) -> u16 {
        self.mana
            .iter()
            .chain(self.classes().iter().flat_map(|(_, amounts)| amounts))
            .map(|x| *x as u16)
            .sum()
    }

    /// Total usable for one spend purpose, without promising a color assignment.
    pub fn usable_total(&self, cost: &ManaCost) -> u16 {
        self.mana
            .iter()
            .chain(
                self.classes()
                    .iter()
                    .filter(|(class, _)| class.allows(&cost.purpose))
                    .flat_map(|(_, amounts)| amounts),
            )
            .map(|amount| u16::from(*amount))
            .sum()
    }

    /// Pooled mana by W/U/B/R/G/C from ordinary mana and classes allowed for `purpose`.
    pub fn usable_colors(&self, purpose: &SpendingContext) -> [u8; 6] {
        let mut available = self.mana;
        for (class, amounts) in self.classes() {
            if class.allows(purpose) {
                for (total, amount) in available.iter_mut().zip(amounts) {
                    *total = total.saturating_add(*amount);
                }
            }
        }
        available
    }

    /// The most units of this pool one payment of `cost` can spend: a maximum
    /// assignment of units to pips, over the classes the purpose allows. A
    /// colored pip takes its own color first, which never costs a unit a
    /// hybrid or generic pip could have used instead.
    pub fn spendable_units(&self, cost: &ManaCost) -> u16 {
        debug_assert!(
            cost.monocolored_hybrid().is_empty(),
            "monocolored hybrid pips must be announced before payment"
        );
        fn hybrids(mut available: [u8; 6], pips: &[[Color; 2]], generic: u16) -> u16 {
            let Some((pip, rest)) = pips.split_first() else {
                return available
                    .iter()
                    .map(|n| u16::from(*n))
                    .sum::<u16>()
                    .min(generic);
            };
            let mut best = hybrids(available, rest, generic);
            for slot in ManaTypeSet::hybrid(*pip).iter() {
                if available[slot] > 0 {
                    available[slot] -= 1;
                    best = best.max(1 + hybrids(available, rest, generic));
                    available[slot] += 1;
                }
            }
            best
        }
        let mut available = self.usable_colors(&cost.purpose);
        let mut spent = 0;
        for (amount, required) in available.iter_mut().zip(cost.cost) {
            let used = (*amount).min(required);
            *amount -= used;
            spent += u16::from(used);
        }
        if cost.has_phyrexian() {
            for (amount, required) in available.iter_mut().zip(cost.phyrexian) {
                let used = (*amount).min(required);
                *amount -= used;
                spent += u16::from(used);
            }
        }
        let generic = u16::from(cost.generic()) + u16::from(cost.phyrexian_any);
        if cost.hybrid.is_empty() {
            let rem = available.iter().map(|n| u16::from(*n)).sum::<u16>();
            return spent + rem.min(generic);
        }
        spent + hybrids(available, &cost.hybrid, generic)
    }

    /// Color feasibility only; this never chooses which class is spent.
    pub fn can_pay(&self, cost: &ManaCost) -> bool {
        debug_assert!(
            cost.monocolored_hybrid().is_empty(),
            "monocolored hybrid pips must be announced before payment"
        );
        fn hybrids(mut available: [u8; 6], pips: &[[Color; 2]], generic: u16) -> bool {
            let Some((pip, rest)) = pips.split_first() else {
                return available.iter().map(|n| u16::from(*n)).sum::<u16>() >= generic;
            };
            for slot in ManaTypeSet::hybrid(*pip).iter() {
                if available[slot] > 0 {
                    available[slot] -= 1;
                    if hybrids(available, rest, generic) {
                        return true;
                    }
                    available[slot] += 1;
                }
            }
            false
        }
        let mut available = self.usable_colors(&cost.purpose);
        for (amount, required) in available.iter_mut().zip(cost.cost) {
            let Some(left) = amount.checked_sub(required) else {
                return false;
            };
            *amount = left;
        }
        if cost.has_phyrexian() {
            for (amount, required) in available.iter_mut().zip(cost.phyrexian) {
                let Some(left) = amount.checked_sub(required) else {
                    return false;
                };
                *amount = left;
            }
        }
        let generic = u16::from(cost.generic()) + u16::from(cost.phyrexian_any);
        if cost.hybrid.is_empty() {
            return available.iter().map(|n| u16::from(*n)).sum::<u16>() >= generic;
        }
        hybrids(available, &cost.hybrid, generic)
    }

    /// One unit of one class pays the next colored/hybrid/generic pip. The
    /// caller checks the remaining obligations before offering any selection.
    pub fn spending_choices(&self, cost: &ManaCost) -> Vec<ManaSpendChoice> {
        // Every eligible unit pays the same next pip, so the remaining cost
        // is independent of its color and class.
        let Some((allowed, remaining)) = cost.pop_next_pip() else {
            return Vec::new();
        };
        let mut result = Vec::new();
        for (class, amounts) in self.amounts_by_class() {
            if class.is_some_and(|class| !class.allows(&cost.purpose)) {
                continue;
            }
            for color in allowed.iter() {
                if amounts[color] == 0 {
                    continue;
                }
                let mut unit_amounts = [0; 6];
                unit_amounts[color] = 1;
                let unit = match class {
                    Some(class) => Self::of_class(class.clone(), unit_amounts),
                    None => Self {
                        mana: unit_amounts,
                        ..Self::default()
                    },
                };
                result.push(ManaSpendChoice {
                    unit,
                    remaining: remaining.clone(),
                });
            }
        }
        result
    }

    /// Spend one unit directly from `mana` (`class_index == None`) or
    /// `classes[i]` (`Some(i)`), avoiding heap construction of a unit `Mana`.
    pub fn spend_one(&mut self, class_index: Option<usize>, color: usize) {
        match class_index {
            None => {
                self.mana[color] = self.mana[color]
                    .checked_sub(1)
                    .expect("selected ordinary mana");
            }
            Some(index) => {
                let classes = self.classes.as_mut().expect("selected mana class");
                classes[index].1[color] = classes[index].1[color]
                    .checked_sub(1)
                    .expect("selected class mana");
                if classes[index].1 == [0; 6] {
                    classes.remove(index);
                    if classes.is_empty() {
                        self.classes = None;
                    }
                }
            }
        }
    }

    /// Remove exactly the selected mana. No ordering preference is applied
    /// here.
    pub fn spend(&mut self, unit: &Mana) {
        for (amount, spent) in self.mana.iter_mut().zip(unit.mana) {
            *amount = amount.checked_sub(spent).expect("selected pooled mana");
        }
        for (class, amounts) in unit.classes() {
            let available = self.class_mut(class);
            for (color, spent) in amounts.iter().enumerate() {
                available[color] = available[color]
                    .checked_sub(*spent)
                    .expect("selected class");
            }
        }
        self.prune();
    }

    /// Whether every unit in `unit` is present in `self`.
    pub fn contains(&self, unit: &Mana) -> bool {
        self.mana
            .iter()
            .zip(unit.mana)
            .all(|(available, needed)| *available >= needed)
            && unit.classes().iter().all(|(class, needed)| {
                let available = self.class_of(class);
                available
                    .iter()
                    .zip(needed)
                    .all(|(have, need)| *have >= *need)
            })
    }

    /// Tag every unit in `self` with `expiry`.
    pub fn with_expiry(self, expiry: ManaExpiry) -> Self {
        if expiry == ManaExpiry::Step {
            return self;
        }
        let mut out = Self::default();
        if self.mana != [0; 6] {
            out.add_class(&ManaClass::from(expiry), self.mana);
        }
        for (class, amounts) in self.classes() {
            let mut class = class.clone();
            class.expiry = expiry;
            out.add_class(&class, *amounts);
        }
        out
    }

    /// Total mana in this pool whose expiry matches `expiry`.
    pub fn expiry_total(&self, expiry: ManaExpiry) -> u16 {
        let mut total: u16 = if expiry == ManaExpiry::Step {
            self.mana.iter().map(|&n| u16::from(n)).sum()
        } else {
            0
        };
        for (class, amounts) in self.classes() {
            if class.expiry == expiry {
                total += amounts.iter().map(|&n| u16::from(n)).sum::<u16>();
            }
        }
        total
    }

    pub fn clear(&mut self) {
        // CR 106.4 — Unspent mana empties from pools as steps/phases end.
        self.mana = [0; 6];
        self.classes = None;
    }
}

/// What happens to an expiring mana unit as a step or phase ends (CR 106.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmptyDisposition {
    /// Empties from the pool.
    Drop,
    /// Survives as step-scoped mana of its current color (e.g. keep red mana).
    Keep,
    /// Survives as step-scoped mana of `Color` (e.g. Ozai, the Phoenix King).
    Recolor(Color),
}

/// Counts from one step-end pool emptying pass, for capture accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmptySummary {
    pub regular_expired: u16,
    pub regular_lost: u16,
    pub combat_lost: u16,
    pub remaining_non_combat: u16,
}

/// One pooled unit: its class (`None` for ordinary mana), its color as
/// `Mana.mana` indexes it, and the object that produced it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
struct PooledUnit {
    #[serde(skip_serializing_if = "Option::is_none")]
    class: Option<ManaClass>,
    color: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    origin: Option<ManaOrigin>,
}

impl PooledUnit {
    fn mana(&self) -> Mana {
        let mut mana = Mana::default();
        *self.slot(&mut mana) = 1;
        mana
    }

    fn spent(&self, purpose: &SpendingContext) -> SpentMana {
        SpentMana {
            color: self.color,
            source: self.origin,
            effect: self
                .class
                .as_ref()
                .and_then(|class| class.effect.as_ref())
                .filter(|effect| effect.applies(purpose))
                .cloned(),
        }
    }

    fn slot<'a>(&self, mana: &'a mut Mana) -> &'a mut u8 {
        let amounts = match &self.class {
            Some(class) => mana.class_mut(class),
            None => &mut mana.mana,
        };
        &mut amounts[self.color as usize]
    }
}

/// Adjacent equal units share storage. Equality compares canonical runs, while
/// hashes and snapshots retain the original sequence of individual units.
#[derive(Clone, Default, PartialEq, Eq)]
struct PooledUnits {
    runs: Vec<(PooledUnit, u8)>,
}

impl PooledUnits {
    fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    fn len(&self) -> usize {
        self.runs.iter().map(|(_, count)| usize::from(*count)).sum()
    }

    fn iter(&self) -> impl Iterator<Item = &PooledUnit> {
        self.runs
            .iter()
            .flat_map(|(unit, count)| std::iter::repeat_n(unit, usize::from(*count)))
    }

    fn push(&mut self, unit: PooledUnit, count: u8) {
        if let Some((last, previous)) = self.runs.last_mut() {
            if *last == unit {
                *previous += count;
                return;
            }
        }
        self.runs.push((unit, count));
    }

    fn run_at(&self, mut index: usize) -> usize {
        self.runs
            .iter()
            .position(|(_, count)| {
                if index < usize::from(*count) {
                    return true;
                }
                index -= usize::from(*count);
                false
            })
            .expect("pooled unit index out of bounds")
    }

    fn remove(&mut self, run: usize, amount: u8) {
        self.runs[run].1 -= amount;
        if self.runs[run].1 == 0 {
            self.runs.remove(run);
            if run > 0 && run < self.runs.len() && self.runs[run - 1].0 == self.runs[run].0 {
                let (_, count) = self.runs.remove(run);
                self.runs[run - 1].1 += count;
            }
        }
    }
}

impl std::fmt::Debug for PooledUnits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl std::hash::Hash for PooledUnits {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for unit in self.iter() {
            unit.hash(state);
        }
    }
}

impl serde::Serialize for PooledUnits {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for unit in self.iter() {
            seq.serialize_element(unit)?;
        }
        seq.end()
    }
}

/// A player's mana pool: the mana and, unit for unit, where it came from.
///
/// A property a rule reads belongs in `ManaClass`; the origin only names
/// which object produced a unit. Units of one class and color are
/// interchangeable by rule (CR 106.4), so spending takes the oldest: no
/// choice is hidden and payment search compares `Mana` alone.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
pub struct ManaPool {
    #[serde(flatten)]
    mana: Mana,
    #[serde(skip_serializing_if = "PooledUnits::is_empty")]
    units: PooledUnits,
}

impl ManaPool {
    pub fn mana(&self) -> &Mana {
        &self.mana
    }

    fn add_units(&mut self, unit: PooledUnit, count: u8) {
        let slot = unit.slot(&mut self.mana);
        let gained = count.min(u8::MAX - *slot);
        if gained > 0 {
            *slot += gained;
            self.units.push(unit, gained);
        }
    }

    /// Add `mana` produced by `origin` (`None` for mana no object produced).
    pub fn add(&mut self, mana: &Mana, origin: Option<ManaOrigin>) {
        for (class, amounts) in mana.amounts_by_class() {
            for (color, &count) in amounts.iter().enumerate() {
                if count > 0 {
                    self.add_units(
                        PooledUnit {
                            class: class.cloned(),
                            color: color as u8,
                            origin,
                        },
                        count,
                    );
                }
            }
        }
        self.check();
    }

    /// Join `other`'s units, keeping their origins, after this pool's.
    pub fn absorb(&mut self, other: ManaPool) {
        for (unit, count) in other.units.runs {
            self.add_units(unit, count);
        }
        self.check();
    }

    /// Remove exactly the selected mana and return each unit as it was
    /// spent: its origin, and its class's rider when that applies to
    /// `purpose`. The oldest unit of a class and color is spent first.
    pub fn spend(&mut self, unit: &Mana, purpose: &SpendingContext) -> Vec<SpentMana> {
        self.mana.spend(unit);
        let mut spent = Vec::new();
        for (class, amounts) in unit.amounts_by_class() {
            for (color, &amount) in amounts.iter().enumerate() {
                let mut left = amount;
                while left > 0 {
                    let run = self
                        .units
                        .runs
                        .iter()
                        .position(|(pooled, _)| {
                            pooled.color as usize == color && pooled.class.as_ref() == class
                        })
                        .expect("a pooled unit has an origin entry");
                    let (pooled, count) = &self.units.runs[run];
                    let take = left.min(*count);
                    spent.extend(std::iter::repeat_n(
                        pooled.spent(purpose),
                        usize::from(take),
                    ));
                    self.units.remove(run, take);
                    left -= take;
                }
            }
        }
        self.check();
        spent
    }

    /// How many units the pool holds. Units added later come after them, so
    /// a count taken before a production marks where its mana begins.
    pub fn unit_count(&self) -> usize {
        self.units.len()
    }

    /// The color of the pooled unit at `index` (W/U/B/R/G/C, as `Mana.mana`
    /// indexes it).
    pub fn unit_color(&self, index: usize) -> u8 {
        self.units.runs[self.units.run_at(index)].0.color
    }

    /// The pooled unit at `index`, as one unit of `Mana`.
    pub fn unit(&self, index: usize) -> Mana {
        self.units.runs[self.units.run_at(index)].0.mana()
    }

    /// Spend exactly the unit at `index` toward `purpose`, keeping its
    /// origin: the unit a production just added, not the oldest of its kind.
    pub fn spend_at(&mut self, index: usize, purpose: &SpendingContext) -> SpentMana {
        let run = self.units.run_at(index);
        let pooled = &self.units.runs[run].0;
        self.mana.spend(&pooled.mana());
        let spent = pooled.spent(purpose);
        self.units.remove(run, 1);
        self.check();
        spent
    }

    /// Apply step-end emptying across every pooled class and unit in one pass.
    /// Non-expiring classes keep their expiry intact; expiring units follow
    /// `on_expire(color)` (`Drop | Keep | Recolor(Color)`) and drop their
    /// special expiry duration when retained.
    pub fn empty_expiring(
        &mut self,
        expires: impl Fn(ManaExpiry) -> bool,
        on_expire: impl Fn(Color) -> EmptyDisposition,
    ) -> EmptySummary {
        let mut summary = EmptySummary::default();
        if self.units.is_empty() {
            return summary;
        }
        let mut regular_kept = Self::default();
        let mut combat_kept = Self::default();
        let original = std::mem::take(self);
        for unit in original.units.iter() {
            let expiry = unit.class.as_ref().map_or(ManaExpiry::Step, |c| c.expiry);
            if !expires(expiry) {
                self.add_units(unit.clone(), 1);
                continue;
            }
            let is_combat = expiry == ManaExpiry::EndOfCombat;
            if !is_combat {
                summary.regular_expired += 1;
            }
            let color = match on_expire(Color::from_index(unit.color)) {
                EmptyDisposition::Drop => {
                    if is_combat {
                        summary.combat_lost += 1;
                    } else {
                        summary.regular_lost += 1;
                    }
                    continue;
                }
                EmptyDisposition::Keep => unit.color,
                EmptyDisposition::Recolor(target) => target as u8,
            };
            let class = unit.class.clone().and_then(|mut c| {
                c.expiry = ManaExpiry::Step;
                (c.restriction.is_some() || c.effect.is_some()).then_some(c)
            });
            let kept = if is_combat {
                &mut combat_kept
            } else {
                &mut regular_kept
            };
            kept.add_units(
                PooledUnit {
                    class,
                    color,
                    origin: unit.origin,
                },
                1,
            );
        }
        self.absorb(regular_kept);
        self.absorb(combat_kept);
        summary.remaining_non_combat =
            self.mana.total() - self.mana.expiry_total(ManaExpiry::EndOfCombat);
        summary
    }

    /// The origin of each pooled unit of `class` (`None` for ordinary mana)
    /// and `color`, oldest first.
    pub fn origins<'a>(
        &'a self,
        class: Option<&'a ManaClass>,
        color: Color,
    ) -> impl Iterator<Item = Option<ManaOrigin>> + 'a {
        self.units
            .runs
            .iter()
            .filter(move |(unit, _)| unit.color == color as u8 && unit.class.as_ref() == class)
            .flat_map(|(unit, count)| std::iter::repeat_n(unit.origin, usize::from(*count)))
    }

    /// Every `ObjectId` named as the origin of a pooled mana unit. Exhaustive
    /// destructuring ensures any new id-bearing field on `PooledUnit` or
    /// `ManaOrigin` is accounted for.
    pub fn visit_referenced_objects(&self, mut visit: impl FnMut(crate::game_object::ObjectId)) {
        let Self { mana: _, units } = self;
        for PooledUnit {
            class: _,
            color: _,
            origin,
        } in units.iter()
        {
            if let Some(ManaOrigin {
                object,
                definition: _,
            }) = origin
            {
                visit(*object);
            }
        }
    }

    fn check(&self) {
        #[cfg(debug_assertions)]
        {
            let mut counted = Mana::default();
            for (unit, count) in &self.units.runs {
                debug_assert!(*count > 0);
                *unit.slot(&mut counted) += count;
            }
            debug_assert_eq!(counted, self.mana, "pool origins disagree with its mana");
        }
    }
}

impl std::ops::Deref for ManaPool {
    type Target = Mana;

    fn deref(&self) -> &Mana {
        &self.mana
    }
}

impl PartialEq<Mana> for ManaPool {
    fn eq(&self, other: &Mana) -> bool {
        self.mana == *other
    }
}

/// Mana no object produced: a constructed position's pool.
impl From<Mana> for ManaPool {
    fn from(mana: Mana) -> Self {
        let mut pool = Self::default();
        pool.add(&mana, None);
        pool
    }
}

#[cfg(test)]
mod tests {
    use super::{Mana, ManaCost, ManaRestriction, SpendPredicate, SpendingContext, SpendingObject};
    use crate::card::CardType;
    use crate::predicate::CardPredicate;

    #[test]
    fn spending_predicates_match_composed_cast_and_activation_subjects() {
        let predicate = CardPredicate {
            any_of: vec![
                CardPredicate::card_type(CardType::Artifact),
                CardPredicate::subtype("Ally"),
            ],
            ..CardPredicate::excluding(CardPredicate::subtype("Equipment"))
        };
        let spell = SpendPredicate::Spell(predicate.clone());
        let activation = SpendPredicate::activated(predicate);
        let ally = SpendingContext::cast(["Ally"], [CardType::Creature]);
        let equipment = SpendingContext::cast(["Equipment"], [CardType::Artifact]);
        let changeling = SpendingContext::Activate {
            zone: crate::zone::ZoneType::Battlefield,
            source: SpendingObject::new(
                [],
                true,
                &crate::card::CardTypes::new([CardType::Creature]),
                0,
            ),
            equip: false,
        };
        assert!(spell.matches(&ally));
        assert!(!spell.matches(&equipment));
        assert!(!spell.matches(&changeling));
        assert!(!activation.matches(&ally));
        assert!(activation.matches(&changeling));
        assert!(!activation.matches(&SpendingContext::ability(["Ally", "Equipment"])));
        assert!(!activation.matches(&SpendingContext::Resolving));
        let equip = SpendPredicate::equip();
        assert!(!equip.matches(&changeling));
        assert!(equip.matches(&SpendingContext::Activate {
            zone: crate::zone::ZoneType::Battlefield,
            source: SpendingObject::new(
                ["Equipment"],
                false,
                &crate::card::CardTypes::new([CardType::Artifact]),
                0,
            ),
            equip: true,
        }));
    }

    #[test]
    #[should_panic(
        expected = "activation spending predicates can only read card types, subtypes and colors"
    )]
    fn spending_activation_rejects_predicates_that_read_beyond_the_snapshot() {
        SpendPredicate::activated(
            CardPredicate::creature().and_not(CardPredicate::keyword(crate::card::Keyword::Flying)),
        );
    }

    /// CR 609.4b: "as though it were mana of any color" lets any mana pay a
    /// colored or hybrid symbol, while {C} still takes colorless mana; "any
    /// type" lets any mana pay every symbol. X and the purpose survive.
    #[test]
    fn any_color_spending_keeps_colorless_symbols() {
        use super::ManaSpending;
        let cost = ManaCost::parse("{X}{1}{C}{U}{R/G}");
        let any_color = cost.clone().spent_as(ManaSpending::AnyColor);
        assert_eq!(any_color, {
            let mut expected = ManaCost::parse("{X}{3}{C}");
            expected.purpose = cost.purpose.clone();
            expected
        });
        let red = Mana::parse("RRRR");
        assert!(!red.can_pay(&any_color.with_x(0)));
        assert!(Mana::parse("RRRC").can_pay(&any_color.with_x(0)));
        let any_type = cost.spent_as(ManaSpending::AnyType);
        assert!(red.can_pay(&any_type.with_x(0)));
    }

    #[test]
    fn scaling_production_matches_adding_each_class_and_color() {
        use super::{ManaExpiry, SpendEffect};

        let mut production = Mana::parse("WUUBRRG200");
        production.add(&Mana::restricted_to(
            ManaRestriction::spell(["Lesson"]),
            [4, 0, 0, 0, 200, 0],
        ));
        let rider = SpendEffect::CreatureEntersWithPlusOneCounter {
            without_subtype: "Human".into(),
        };
        production.add(
            &Mana::of_class(rider.into(), [100, 0, 3, 0, 0, 0]).with_expiry(ManaExpiry::EndOfTurn),
        );
        let mut repeated = Mana::default();
        for factor in 0..=u8::MAX {
            let mut scaled = production.clone();
            scaled.scale(factor);
            assert_eq!(scaled, repeated, "factor {factor}");
            repeated.add(&production);
        }
    }

    #[test]
    fn pooled_runs_preserve_unit_order_in_snapshots_hashes_and_receipts() {
        use super::{Color, ManaPool, PooledUnit};
        use crate::{card::CardDefId, game_object::ObjectId, payment::ManaOrigin};
        use std::hash::{DefaultHasher, Hash, Hasher};

        let origin = |slot| {
            Some(ManaOrigin {
                object: ObjectId::in_slot(slot, 0),
                definition: CardDefId(1),
            })
        };
        let green = Mana::single(Color::Green);
        let blue = Mana::single(Color::Blue);
        let mut lot = green.clone();
        lot.scale(81);
        let mut pool = ManaPool::default();
        pool.add(&lot, origin(1));
        pool.add(&blue, origin(2));
        pool.add(&lot, origin(1));
        pool.add(&lot, origin(2));

        assert_eq!(pool.unit_count(), 244);
        assert_eq!(pool.units.runs.len(), 4);
        assert_eq!(pool.unit_color(81), Color::Blue as u8);
        assert_eq!(pool.unit(82), green);
        let purpose = SpendingContext::default();
        assert_eq!(pool.spend_at(81, &purpose).source, origin(2));
        assert_eq!(pool.spend_at(162, &purpose).source, origin(2));
        let mut expected = ManaPool::default();
        expected.add(&lot, origin(1));
        expected.add(&lot, origin(1));
        expected.add(&lot, origin(2));
        expected.spend_at(expected.unit_count() - 1, &purpose);
        assert_eq!(pool, expected);
        assert_eq!(pool.units.runs.len(), 2);

        let mut expanded = Vec::new();
        for (slot, count) in [(1, 162), (2, 80)] {
            expanded.extend(std::iter::repeat_n(
                PooledUnit {
                    color: Color::Green as u8,
                    class: None,
                    origin: origin(slot),
                },
                count,
            ));
        }
        let mut legacy = DefaultHasher::new();
        pool.mana().hash(&mut legacy);
        expanded.hash(&mut legacy);
        let mut current = DefaultHasher::new();
        pool.hash(&mut current);
        assert_eq!(current.finish(), legacy.finish());
        assert_eq!(
            serde_json::to_value(&pool).unwrap(),
            serde_json::json!({
                "mana": [0, 0, 0, 0, 242, 0], "units": expanded,
            })
        );

        let mut payment = green;
        payment.scale(165);
        let spent = pool.spend(&payment, &purpose);
        assert_eq!(
            spent.iter().map(|u| u.source).collect::<Vec<_>>(),
            expanded[..165].iter().map(|u| u.origin).collect::<Vec<_>>()
        );
        assert_eq!(
            pool.origins(None, Color::Green).collect::<Vec<_>>(),
            vec![origin(2); 77]
        );
    }

    #[test]
    fn a_saturated_pool_keeps_the_oldest_origins_after_joining_or_recoloring() {
        use super::{Color, EmptyDisposition, ManaExpiry, ManaPool};
        use crate::{card::CardDefId, game_object::ObjectId, payment::ManaOrigin};

        let producer = Some(ManaOrigin {
            object: ObjectId::in_slot(1, 0),
            definition: CardDefId(1),
        });
        let mut red = Mana::single(Color::Red);
        red.scale(200);
        let mut later = Mana::single(Color::Red);
        later.scale(100);
        let expected = std::iter::repeat_n(None, 200)
            .chain(std::iter::repeat_n(producer, 55))
            .collect::<Vec<_>>();

        let mut joined = ManaPool::from(red);
        let mut addition = ManaPool::default();
        addition.add(&later, producer);
        joined.absorb(addition);
        assert_eq!(joined.total(), 255);
        assert_eq!(
            joined.origins(None, Color::Red).collect::<Vec<_>>(),
            expected
        );

        // Retained combat mana comes after retained regular mana, even if
        // it entered the pool first. Recolor both into the same capped slot.
        let mut recolored = ManaPool::default();
        recolored.add(&later.with_expiry(ManaExpiry::EndOfCombat), producer);
        let mut green = Mana::single(Color::Green);
        green.scale(200);
        recolored.add(&green, None);
        recolored.empty_expiring(|_| true, |_| EmptyDisposition::Recolor(Color::Red));
        assert_eq!(recolored, joined);
    }

    #[test]
    fn empty_expiring_applies_drop_keep_and_recolor_by_expiry() {
        use super::{Color, EmptyDisposition, ManaClass, ManaExpiry, ManaPool};

        let mut pool = ManaPool::default();
        pool.add(&Mana::parse("RG"), None);
        pool.add(&Mana::parse("R").with_expiry(ManaExpiry::EndOfCombat), None);
        pool.add(&Mana::parse("UG").with_expiry(ManaExpiry::EndOfTurn), None);

        // Ordinary step end with keep-red: Step R stays as Step, Step G drops,
        // EndOfCombat and EndOfTurn survive intact.
        let summary = pool.empty_expiring(
            |e| e == ManaExpiry::Step,
            |c| {
                if c == Color::Red {
                    EmptyDisposition::Keep
                } else {
                    EmptyDisposition::Drop
                }
            },
        );
        assert_eq!(summary.regular_expired, 2);
        assert_eq!(summary.regular_lost, 1);
        assert_eq!(summary.combat_lost, 0);
        assert_eq!(pool.mana.mana, [0, 0, 0, 1, 0, 0]);
        assert_eq!(pool.expiry_total(ManaExpiry::EndOfCombat), 1);
        assert_eq!(pool.expiry_total(ManaExpiry::EndOfTurn), 2);

        // End of combat with Ozai (Recolor(Red)): Step + EndOfCombat become
        // Step Red, EndOfTurn survives intact.
        let summary = pool.empty_expiring(
            |e| matches!(e, ManaExpiry::Step | ManaExpiry::EndOfCombat),
            |_| EmptyDisposition::Recolor(Color::Red),
        );
        assert_eq!(summary.combat_lost, 0);
        assert_eq!(pool.mana.mana, [0, 0, 0, 2, 0, 0]);
        assert_eq!(pool.expiry_total(ManaExpiry::EndOfCombat), 0);
        assert_eq!(
            pool.class_of(&ManaClass::from(ManaExpiry::EndOfTurn)),
            [0, 1, 0, 0, 1, 0]
        );
    }

    #[test]
    fn spendable_units_count_a_maximum_assignment_to_pips() {
        let cost = ManaCost::parse("1G");
        assert_eq!(Mana::parse("G").spendable_units(&cost), 1);
        assert_eq!(Mana::parse("R").spendable_units(&cost), 1);
        // Only one red unit fits: the other pip needs green.
        assert_eq!(Mana::parse("RR").spendable_units(&cost), 1);
        assert_eq!(Mana::parse("RG").spendable_units(&cost), 2);
        assert_eq!(Mana::parse("GGG").spendable_units(&cost), 2);
        // A hybrid pip takes either colour and may be left for a source.
        let hybrid = ManaCost::parse("{U/R}{R}");
        assert_eq!(Mana::parse("U").spendable_units(&hybrid), 1);
        assert_eq!(Mana::parse("RR").spendable_units(&hybrid), 2);
        assert_eq!(Mana::parse("G").spendable_units(&hybrid), 0);
    }

    #[test]
    fn hybrid_feasibility_backtracks_and_preserves_required_colors() {
        let cost = ManaCost::parse("{1}{U/R}{U/B}{R}");
        assert_eq!(cost.mana_value, 4);
        assert!(Mana::parse("1URR").can_pay(&cost));
        assert!(!Mana::parse("1UUU").can_pay(&cost));
        let cost = ManaCost::parse("{U/R}{U/B}");
        assert!(Mana::parse("UR").can_pay(&cost));
    }

    #[test]
    fn hybrid_cost_arithmetic_keeps_pips_and_color_identity() {
        use super::{Color, Colors};
        let cost = ManaCost::parse("{2}{R/W}{R/W}{R/W}");
        assert_eq!(cost.mana_value, 5);
        assert_eq!(cost.colors(), Colors::from([Color::Red, Color::White]));
        let reduced = cost.reduced_generic(1);
        assert_eq!(reduced.mana_value, 4);
        assert!(Mana::parse("1RRW").can_pay(&reduced));
        let kicked = reduced.plus(&ManaCost::parse("1G"));
        assert_eq!(kicked.mana_value, 6);
        assert!(Mana::parse("2RRWG").can_pay(&kicked));
        assert_eq!(kicked.with_generic(0).mana_value, 4);
    }

    #[test]
    fn phyrexian_cost_keeps_printed_symbols_and_can_be_spent_as_any_color() {
        use super::{Color, Colors, ManaSpending};

        let cost = ManaCost::parse("{1}{U/P}{B/P}{C}");
        assert_eq!(cost.mana_value, 4);
        assert_eq!(cost.colors(), Colors::from([Color::Blue, Color::Black]));
        assert_eq!(cost.symbols_of(&Colors::from([Color::Black])), 1);
        assert!(Mana::parse("1UBC").can_pay(&cost));
        assert!(!Mana::parse("1BGC").can_pay(&cost));
        assert_eq!(Mana::parse("1BGC").spendable_units(&cost), 3);
        assert_eq!(cost.reduced_generic(2).phyrexian, cost.phyrexian);
        let remaining = cost.paid_with(Color::Blue as u8).remove(0);
        assert_eq!(cost.less(&remaining), ManaCost::parse("{U/P}"));

        let relaxed = cost.spent_as(ManaSpending::AnyColor);
        assert_eq!(relaxed.phyrexian_any, 2);
        assert!(Mana::parse("3C").can_pay(&relaxed));
        assert!(!Mana::parse("GGGG").can_pay(&relaxed));
        assert_eq!(relaxed.less_phyrexian_pip(None).mana_value, 3);
        let ordinary = serde_json::to_value(ManaCost::parse("{2}{B}")).unwrap();
        assert!(ordinary.get("phyrexian").is_none());
        assert!(ordinary.get("phyrexian_any").is_none());
    }

    #[test]
    fn colored_reductions_spill_into_generic_but_never_other_colors() {
        for (cost, reduction, expected) in [
            ("{5}{W}{W}{U}{R}", "{W}{W}{W}{U}{B}{R}{G}", "{2}"),
            ("{1}{U}{U}", "{W}{W}{W}", "{U}{U}"),
            ("{3}{G}", "{2}{G}{G}", "{0}"),
            ("{X}{2}{R/W}{R}", "{R}{R}{R}", "{X}{R/W}"),
        ] {
            assert_eq!(
                ManaCost::parse(cost).reduced_by(&ManaCost::parse(reduction)),
                ManaCost::parse(expected),
                "{cost} less {reduction}"
            );
        }
    }

    #[test]
    fn hybrid_reductions_follow_cr_118_7e() {
        for (cost, reduction, expected) in [
            ("{5}{R/G}{R/G}", "{3}{R/G}", "{2}{R/G}"),
            ("{R}{G}", "{R/G}", "{R/G}"),
            ("{2}{R}", "{R/G}", "{2}"),
            ("{3}", "{R/G}", "{2}"),
            ("{2}{R/G}", "{R}", "{1}{R/G}"),
            ("{C}{W}{U}{B}{R}{G}", "{R}{W}{B}", "{C}{U}{G}"),
        ] {
            assert_eq!(
                ManaCost::parse(cost).reduced_by(&ManaCost::parse(reduction)),
                ManaCost::parse(expected),
                "{cost} less {reduction}"
            );
        }
    }

    #[test]
    fn x_counts_zero_until_its_value_is_chosen() {
        let cost = ManaCost::parse("{X}{R}{R}{R}");
        assert_eq!((cost.x, cost.mana_value), (1, 3));
        let paid = cost.with_x(2);
        assert_eq!((paid.x, paid.mana_value, paid.generic()), (0, 5, 2));
        assert_eq!(ManaCost::parse("{X}{X}{B}").with_x(3).generic(), 6);
    }

    #[test]
    fn repricing_saturated_costs_keeps_non_generic_pips() {
        let mut cost = ManaCost::parse("{X}{X}{4}{R}{C}{B/P}{U/W}{2/G}");
        cost.announce_x(200);
        assert_eq!((cost.x, cost.generic(), cost.mana_value), (0, 255, 255));
        cost.set_generic(1);
        assert_eq!(cost, ManaCost::parse("{1}{R}{C}{B/P}{U/W}{2/G}"));

        cost.phyrexian_any = 250;
        cost.set_generic(0);
        assert_eq!(cost.mana_value, 255);
    }

    #[test]
    fn spending_choices_keep_color_restriction_rider_and_expiry() {
        let rider: super::ManaClass = super::SpendEffect::CreatureEntersWithPlusOneCounter {
            without_subtype: "Human".into(),
        }
        .into();
        let mut pool = Mana::parse("WU");
        pool.add(&Mana::of_class(rider.clone(), [1, 0, 0, 0, 0, 0]));
        pool.add(
            &Mana::of_class(rider, [1, 0, 0, 0, 0, 0]).with_expiry(super::ManaExpiry::EndOfCombat),
        );
        pool.add(&Mana::restricted_to(
            ManaRestriction::spell(["Lesson"]),
            [0, 0, 0, 0, 2, 0],
        ));
        let cost = ManaCost::parse("1");
        assert_eq!(pool.spending_choices(&cost).len(), 4);
        assert!(pool.spending_choices(&ManaCost::parse("G")).is_empty());
        let spell = ManaCost {
            purpose: SpendingContext::cast(["Lesson"], [CardType::Creature]),
            ..cost.clone()
        };
        let options = pool.spending_choices(&spell);
        assert_eq!(options.len(), 5);
        for choice in options {
            let mut remaining = super::ManaPool::from(pool.clone());
            let receipt = remaining.spend(&choice.unit, &spell.purpose);
            assert_eq!(remaining.total(), pool.total() - 1);
            assert_eq!(receipt.len(), 1);
            assert_eq!(
                u8::from(receipt[0].effect.is_some()),
                u8::from(
                    choice
                        .unit
                        .classes()
                        .iter()
                        .any(|(class, _)| class.effect.is_some())
                )
            );
        }
        assert_eq!(
            Mana::parse("WU").spending_choices(&ManaCost::parse("{W/U}")),
            Mana::parse("WU").spending_choices(&cost)
        );
    }

    #[test]
    fn parse_and_pay_mana() {
        let mut mana = Mana::parse("2RG");
        let cost = ManaCost::parse("1RG");
        assert!(mana.can_pay(&cost));
        mana.spend(&Mana::parse("1RG"));
        assert_eq!(mana.total(), 1);
    }

    #[test]
    fn colored_and_generic_cost_consumes_required_units() {
        use super::Color;
        let mut mana = Mana::default();
        mana.mana[Color::Colorless as usize] = 2;
        mana.mana[Color::Green as usize] = 1;

        let cost = ManaCost::parse("2G");
        assert!(mana.can_pay(&cost));
        mana.spend(&Mana::parse("2G"));

        assert_eq!(mana.mana[Color::Colorless as usize], 0);
        assert_eq!(mana.mana[Color::Green as usize], 0);
    }

    #[test]
    fn generic_cost_can_preserve_colored_mana() {
        use super::Color;
        let mut mana = Mana::default();
        mana.mana[Color::Colorless as usize] = 1;
        mana.mana[Color::Red as usize] = 1;

        let cost = ManaCost::parse("1");
        assert_eq!(mana.spending_choices(&cost).len(), 2);
        mana.spend(&Mana::parse("1"));

        // Colorless spent, red preserved
        assert_eq!(mana.mana[Color::Colorless as usize], 0);
        assert_eq!(mana.mana[Color::Red as usize], 1);
    }

    #[test]
    fn restricted_mana_pays_only_its_purposes_with_both_classes_offered() {
        let lesson = ManaRestriction::spell(["Lesson"]);
        let lesson_or_shrine = ManaRestriction::spell(["Lesson", "Shrine"]);
        let ally = ManaRestriction::only(["Ally"], ["Ally"]);
        let mut pool = Mana::restricted_to(lesson_or_shrine.clone(), [0, 1, 0, 0, 0, 0]);
        pool.add(&Mana::restricted_to(lesson.clone(), [0, 1, 0, 0, 0, 0]));
        pool.add(&Mana::restricted_to(ally.clone(), [1, 0, 0, 0, 0, 0]));
        let cost = |text: &str, purpose: SpendingContext| ManaCost {
            purpose,
            ..ManaCost::parse(text)
        };
        assert!(!pool.can_pay(&ManaCost::parse("1")));
        assert!(!pool.can_pay(&cost("U", SpendingContext::cast(["Ally"], []))));
        assert!(pool.can_pay(&cost("W", SpendingContext::ability(["Human", "Ally"]))));
        assert!(pool.can_pay(&cost("U", SpendingContext::cast(["Shrine"], []))));
        assert!(!pool.can_pay(&cost("UU", SpendingContext::cast(["Shrine"], []))));
        // A Lesson spends the Lesson-only mana and keeps the broader class.
        let mut paid = pool.clone();
        let payment = cost("U", SpendingContext::cast(["Lesson"], []));
        assert_eq!(pool.spending_choices(&payment).len(), 2);
        paid.spend(&Mana::restricted_to(lesson.clone(), [0, 1, 0, 0, 0, 0]));
        assert_eq!(paid.restricted_of(&lesson), [0; 6]);
        assert_eq!(paid.restricted_of(&lesson_or_shrine), [0, 1, 0, 0, 0, 0]);
        assert_eq!(paid.classes().len(), 2);
        assert_eq!(pool.restricted_colors(), [1, 2, 0, 0, 0, 0]);
        assert_eq!(ally.describe(), "Ally spells or abilities of Ally sources");
        assert_eq!(lesson_or_shrine.describe(), "Lesson or Shrine spells");
    }

    /// No subtype vocabulary is privileged: a restriction naming any subtype
    /// keeps it, admits exactly that purpose and never pays a resolving cost.
    #[test]
    fn restrictions_name_any_subtype_and_resolving_costs_use_none() {
        let dragon = ManaRestriction::spell(["Dragon"]);
        let elemental_sources = ManaRestriction::only([], ["Elemental"]);
        let mut pool = Mana::restricted_to(dragon.clone(), [0, 0, 0, 1, 0, 0]);
        pool.add(&Mana::restricted_to(
            elemental_sources.clone(),
            [0, 0, 0, 0, 1, 0],
        ));
        assert_eq!(pool.classes().len(), 2);
        assert_eq!(dragon.describe(), "Dragon spells");
        let cost = |text: &str, purpose: SpendingContext| ManaCost {
            purpose,
            ..ManaCost::parse(text)
        };
        let dragon_spell = SpendingContext::cast(["Dragon", "Elder"], [CardType::Creature]);
        assert!(pool.can_pay(&cost("R", dragon_spell.clone())));
        assert!(!pool.can_pay(&cost("G", dragon_spell)));
        // An Elemental spell is not an ability of an Elemental source.
        assert!(!pool.can_pay(&cost("G", SpendingContext::cast(["Elemental"], []))));
        let mut paid = pool.clone();
        paid.spend(&Mana::restricted_to(
            elemental_sources.clone(),
            [0, 0, 0, 0, 1, 0],
        ));
        assert_eq!(paid.restricted_of(&elemental_sources), [0; 6]);
        assert_eq!(paid.restricted_of(&dragon), [0, 0, 0, 1, 0, 0]);
        assert!(!pool.can_pay(&ManaCost::parse("1")));
    }

    #[test]
    fn exclusions_admit_every_other_purpose_including_resolving_costs() {
        let powerstone = ManaRestriction::ExceptNonartifactSpells;
        let pool = Mana::restricted_to(powerstone.clone(), [0, 0, 0, 0, 0, 2]);
        let cost = |purpose: SpendingContext| ManaCost {
            purpose,
            ..ManaCost::parse("2")
        };
        assert!(pool.can_pay(&ManaCost::parse("2")));
        assert!(pool.can_pay(&cost(SpendingContext::ability([]))));
        assert!(pool.can_pay(&cost(SpendingContext::cast([], [CardType::Artifact]))));
        assert!(!pool.can_pay(&cost(SpendingContext::cast([], [CardType::Creature]))));
        assert_eq!(powerstone.describe(), "anything but nonartifact spells");
        // Both eligible classes remain deliberate choices.
        let mut mixed = pool.clone();
        mixed.add(&Mana::restricted_to(
            ManaRestriction::only([], ["Golem"]),
            [0, 0, 0, 0, 0, 1],
        ));
        assert_eq!(
            mixed
                .spending_choices(&cost(SpendingContext::ability(["Golem"])).with_generic(1))
                .len(),
            2
        );
    }

    #[test]
    fn artifact_or_any_ability_restriction_admits_only_those_purposes() {
        let restriction = ManaRestriction::only_predicates(
            [
                SpendPredicate::Spell(CardPredicate::card_type(CardType::Artifact)),
                SpendPredicate::Activated {
                    source: CardPredicate::default(),
                    equip: false,
                    permanent: false,
                },
            ]
            .into(),
        );
        let pool = Mana::restricted_to(restriction.clone(), [0, 0, 0, 1, 0, 0]);
        let cost = |purpose: SpendingContext| ManaCost {
            purpose,
            ..ManaCost::parse("R")
        };
        assert!(pool.can_pay(&cost(SpendingContext::cast([], [CardType::Artifact]))));
        assert!(pool.can_pay(&cost(SpendingContext::ability(["Equipment"]))));
        assert!(!pool.can_pay(&cost(SpendingContext::cast([], [CardType::Creature]))));
        assert!(!pool.can_pay(&cost(SpendingContext::Resolving)));
        assert_eq!(
            restriction.describe(),
            "artifact spells or activated abilities"
        );
    }
}

impl crate::walk::Walk for SpendPredicates {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
        self.0.predicates.walk(v);
    }
}

impl crate::walk::Walk for PooledUnits {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
        for unit in self.iter() {
            unit.walk(v);
        }
    }
}

impl crate::walk::Walk for SpellSnapshot {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
        self.0.walk(v);
    }
}
