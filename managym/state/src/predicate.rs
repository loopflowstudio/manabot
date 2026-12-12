// predicate.rs
// Reusable structural predicates over cards, shared by trigger subjects,
// blocking restrictions, and zone counting (no scattered string compares).

use std::cell::OnceCell;

use super::card::{CardType, CardTypes, Keyword, PrintedCharacteristics};
use super::game_object::{ObjectId, ObjectKind, PlayerId};
use super::mana::{Color, ManaCost};
use super::permanent::{CounterKind, Parity, ValueChoice};
use super::permission::PlayKeyword;
use super::zone::ZoneType;

/// How the candidate relates to the source of the asking ability.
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
pub enum SourceRelation {
    Namesake,
    ChosenColor,
    ChosenSubtype,
    /// A spell of the card type this source chose (CR 205.2a).
    ChosenCardType,
    ChosenName,
    /// Same name as a card the asking ability's set exiled (CR 607.2a).
    ExiledWithSourceName,
    /// Shares a card type with a card the asking ability's set exiled
    /// (CR 607.2a, 205.2a: "if it shares a card type with the exiled card").
    SharesCardTypeWithExiledWithSource,
    /// Shares no land type with a land the asking ability's controller
    /// controls (CR 205.3i). A land with no land type shares none.
    /// Valid only in a resolving selection: `Game::captured_selection_predicate`
    /// replaces it with the controller's land types before any candidate is
    /// read. Any other reader (static, trigger subject, `Each`, count, target)
    /// fails a debug assertion.
    SharesNoLandTypeWithYourLands,
    /// Same name as a legendary permanent the asking source's controller
    /// controls (CR 201.2). An empty name names nothing (CR 201.2a).
    NamesakeOfLegendaryYouControl,
    /// Mana value of the parity the source chose (CR 107.1b, 202.3e: zero is
    /// even, and a spell's X counts on the stack).
    ChosenParity,
    /// Mana value at most the asking source's current power (Loki
    /// Laufeyson's "mana value less than or equal to Loki's power"). Read
    /// from the source's battlefield power; a source that left reads nothing.
    ManaValueAtMostSourcePower,
    /// Power greater than the asking source's current power (Skulk, CR
    /// 702.118a: "can't be blocked by creatures with greater power"). Read
    /// from the source's battlefield power; a source that left reads nothing.
    PowerGreaterThanSource,
    /// Power less than the asking source's current power ("Creatures with
    /// power less than this creature's power can't block it", CR 509.1b).
    /// Read like `PowerGreaterThanSource`.
    PowerLessThanSource,
    /// Mana value equal to the asking source's current power (Jackal,
    /// Genius Geneticist); a spell's X counts on the stack (CR 202.3e).
    ManaValueEqualsSourcePower,
    /// Mana value equal to the number the source chose (CR 607.2d, 202.3e: a
    /// spell's X counts on the stack, and cost changes never alter it).
    ManaValueEqualsChosenNumber,
}

#[derive(Clone, Copy)]
pub struct PredicateSource<'a> {
    pub name: &'a str,
    pub chosen: Option<&'a ValueChoice>,
    /// Whether a card linked-exiled by the asking ability has the given name.
    pub exiled_name: Option<&'a dyn Fn(&str) -> bool>,
    /// The distinct card types linked-exiled by the asking ability (CR 607.2a).
    pub exiled_card_types: Option<&'a dyn Fn() -> CardTypes>,
    /// Whether the asking source's controller controls a legendary
    /// permanent with the given name, as its characteristics are now.
    pub legendary_name_you_control: Option<&'a dyn Fn(&str) -> bool>,
    /// The asking source's current power, when it is on the battlefield.
    pub power: Option<i32>,
    /// The asking source's controller ("you"), when it has one.
    pub controller: Option<PlayerId>,
    /// The asking source's exact appearance, when it has one.
    pub object: Option<ObjectId>,
}

impl SourceRelation {
    #[inline(never)]
    fn matches(
        self,
        source: &PredicateSource<'_>,
        name: &str,
        has_color: impl FnOnce(Color) -> bool,
        has_subtype: impl FnOnce(&str) -> bool,
        has_type: impl Fn(CardType) -> bool,
        mana_value: impl FnOnce() -> u8,
        power: impl FnOnce() -> i32,
    ) -> bool {
        match self {
            Self::Namesake => !name.is_empty() && name == source.name,
            Self::ChosenColor => {
                matches!(source.chosen, Some(ValueChoice::Color(c)) if has_color(*c))
            }
            Self::ChosenSubtype => {
                matches!(source.chosen, Some(ValueChoice::CreatureType(s)) if has_subtype(s))
            }
            Self::ChosenCardType => {
                matches!(source.chosen, Some(ValueChoice::CardType(t)) if has_type(*t))
            }
            Self::ExiledWithSourceName => {
                !name.is_empty() && source.exiled_name.is_some_and(|exiled| exiled(name))
            }
            Self::SharesCardTypeWithExiledWithSource => source
                .exiled_card_types
                .is_some_and(|exiled| exiled().types.into_iter().any(has_type)),
            Self::SharesNoLandTypeWithYourLands => {
                debug_assert!(
                    false,
                    "SharesNoLandTypeWithYourLands is read only through \
                     Game::captured_selection_predicate during a resolving selection"
                );
                false
            }
            Self::ChosenName => {
                matches!(source.chosen, Some(ValueChoice::CardName(n)) if !name.is_empty() && n == name)
            }
            Self::NamesakeOfLegendaryYouControl => {
                !name.is_empty() && source.legendary_name_you_control.is_some_and(|f| f(name))
            }
            Self::ChosenParity => matches!(source.chosen,
                Some(ValueChoice::Parity(parity)) if Parity::of(u32::from(mana_value())) == *parity),
            Self::ManaValueEqualsChosenNumber => matches!(source.chosen,
                Some(ValueChoice::Number(number)) if u32::from(mana_value()) == *number),
            Self::ManaValueAtMostSourcePower => source
                .power
                .is_some_and(|source_power| i32::from(mana_value()) <= source_power),
            Self::PowerGreaterThanSource => source
                .power
                .is_some_and(|source_power| power() > source_power),
            Self::PowerLessThanSource => source
                .power
                .is_some_and(|source_power| power() < source_power),
            Self::ManaValueEqualsSourcePower => source
                .power
                .is_some_and(|source_power| i32::from(mana_value()) == source_power),
        }
    }
}

/// Turn history belongs to the candidate's current graveyard appearance.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, crate::walk::Walk,
)]
pub enum GraveyardArrival {
    Other,
    Battlefield,
    Discarded,
}

impl GraveyardArrival {
    pub fn from_move(from: Option<ZoneType>, discarded: bool) -> Self {
        let from_battlefield = from == Some(ZoneType::Battlefield);
        debug_assert!(!(discarded && from_battlefield));
        if discarded {
            Self::Discarded
        } else if from_battlefield {
            Self::Battlefield
        } else {
            Self::Other
        }
    }
}

/// A structural predicate over cards. Every populated field must match.
/// Deserialization reads a definition's serialized predicate back, so
/// observation vocabularies can enumerate what the encoders describe.
/// Whether a permanent must hold no counters or at least one.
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
    crate::walk::Walk,
)]
#[author(default)]
pub enum CounterPresence {
    #[default]
    Unconstrained,
    Absent,
    Present,
}

impl CounterPresence {
    pub fn is_unconstrained(&self) -> bool {
        *self == Self::Unconstrained
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum CounterPresenceRepr {
    Absent(bool),
    Present(String),
}

impl serde::Serialize for CounterPresence {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Unconstrained => CounterPresenceRepr::Absent(false),
            Self::Absent => CounterPresenceRepr::Absent(true),
            Self::Present => CounterPresenceRepr::Present("present".into()),
        }
        .serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for CounterPresence {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match CounterPresenceRepr::deserialize(deserializer)? {
            CounterPresenceRepr::Absent(false) => Self::Unconstrained,
            CounterPresenceRepr::Absent(true) => Self::Absent,
            CounterPresenceRepr::Present(_) => Self::Present,
        })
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
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    crate::walk::Walk,
)]
#[serde(default)]
#[author(default)]
pub struct CardPredicate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_relation: Option<SourceRelation>,
    /// "named [name]": the object's name as it is (or last was) equals this
    /// one (CR 201.2). An empty name names nothing (CR 201.2a).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub named: Option<Box<str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword: Option<Keyword>,
    /// "with no counters on it" or "with counters on it" (CR 122.1). Only
    /// battlefield permanents carry counters, so card-only matching ignores
    /// `Absent` and refuses `Present`. Serialized under its original
    /// `no_counters` key so existing programs keep their tokens.
    #[serde(
        rename = "no_counters",
        skip_serializing_if = "CounterPresence::is_unconstrained"
    )]
    pub counters: CounterPresence,
    /// An attacking or blocking creature (CR 506.4); only battlefield
    /// permanents are in combat, so card-only matching ignores it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub in_combat: bool,
    /// "attacking alone" (CR 506.5): the only creature still attacking.
    /// Battlefield-only, like `in_combat`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub attacking_alone: bool,
    /// "blocking" (CR 506.4, 509.1g): a creature recorded as blocking,
    /// including one whose attacker left combat. Battlefield-only.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub blocking: bool,
    /// "blocked" (CR 509.1h): an attacking creature that has been blocked,
    /// even after every blocker left combat. Battlefield-only.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub blocked: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub token: bool,
    /// "with a [kind] counter on it": a permanent, or one as it last
    /// existed. Card-only matching refuses it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub with_counter: Option<CounterKind>,
    /// "attacking": all currently attacking permanents, including those put in attacking.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub attacking: bool,
    /// "tapped": only permanents are tapped.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub tapped: bool,
    /// "That entered this turn": the exact battlefield incarnation (CR 400.7).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub entered_this_turn: bool,
    /// "card in a graveyard that was put there from the battlefield this
    /// turn" (Brought Back): game history, so card-only matching refuses it
    /// and the game supplies the arrival history.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub from_battlefield_this_turn: bool,
    /// "card in a graveyard that was put there this turn" from any zone
    /// (Abyssal Harvester): answered by the game from turn history.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub put_into_graveyard_this_turn: bool,
    /// "card in a graveyard that its owner discarded this turn" (mayhem,
    /// CR 702.187a): the exact graveyard appearance, from turn history.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub discarded_this_turn: bool,
    /// "a warped card you own in exile" (CR 702.185b): a card in exile that
    /// warp's delayed trigger exiled. The game answers from its play grant.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub warped: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub subtypes_any: Vec<String>,
    /// Has at least one of these colors ("white or blue"), as its
    /// characteristics are now (layer 5).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub colors_any: Vec<Color>,
    /// "multicolored" is two or more colors (CR 105.2b), as its
    /// characteristics are now (layer 5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_colors: Option<u8>,
    /// Has a mana-cost symbol of this color, including hybrid and Phyrexian.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_mana_symbol: Option<Color>,
    /// The mana cost contains X, regardless of its announced value.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub has_x_in_mana_cost: bool,
    /// Has no abilities after continuous effects are applied (CR 113.12, 613.1f).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub no_abilities: bool,
    /// A face-up card with this keyword ability that plays it ("card with
    /// flashback", "card with warp"). Only cards outside the battlefield can
    /// match.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub play_keyword: Option<PlayKeyword>,
    /// "cast for its warp cost": the permanent's own cast paid that keyword's
    /// cost (CR 400.7d, 702.185a). A copy was never cast. Matches live and
    /// entering permanents; a departure does not record the keyword.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cast_with: Option<PlayKeyword>,
    /// Even mana value includes zero and uses the chosen X on the stack (CR 202.3e).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub even_mana_value: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supertype: Option<Box<str>>,
    /// At least one alternative must match ("artifact or Lesson").
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub any_of: Vec<CardPredicate>,
    /// Every exclusion must fail.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub none_of: Vec<CardPredicate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_power: Option<i32>,
    /// "with toughness N or greater", checked against effective toughness
    /// on the battlefield.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_toughness: Option<u8>,
    /// Card's toughness must be this value or less.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_toughness: Option<u8>,
    /// "Total power and toughness N or less" (CR 208.1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_power_plus_toughness: Option<u8>,
    /// "with toughness greater than its power" (CR 208.1), compared on
    /// effective power and toughness on the battlefield.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub toughness_greater_than_power: bool,
    /// Card must have this card type.
    pub card_type: Option<CardType>,
    /// Card must have at least one of these card types ("artifact,
    /// creature, or enchantment").
    pub card_types_any: Vec<CardType>,
    /// Card must have this subtype (e.g. "Ally", "Lesson").
    pub subtype: Option<String>,
    /// Card's power must be `max_power` or less ("power N or less").
    /// Checked against effective power when a permanent is in play.
    pub max_power: Option<i32>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub attacked_this_turn: bool,
    /// "that was dealt damage this turn" (CR 120.3): a permanent, or one as
    /// it last existed, even if the damage is no longer marked. Card-only
    /// matching refuses it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub dealt_damage_this_turn: bool,
    /// "that dealt damage this turn" (CR 120.2): the permanent dealt positive
    /// damage this turn. Distinct from `dealt_damage_this_turn`, which means
    /// it was dealt damage.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub has_dealt_damage_this_turn: bool,
    /// "that you've put one or more +1/+1 counters on this turn" (CR 122.6):
    /// the permanent's controller put a counter of this kind on this exact
    /// appearance, entry counters included, even if it has since left.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counter_put_by_you_this_turn: Option<crate::permanent::CounterKind>,
    /// "that crewed it this turn" (CR 702.122): the permanent is a creature
    /// that crewed the asking Vehicle this turn, as these exact appearances.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub crewed_source_this_turn: bool,
    /// "Equipped" (CR 301.5c): a battlefield permanent with an Equipment
    /// attached to it. Only battlefield permanents carry attachments.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub equipped: bool,
    /// "Modified" (CR 700.9): a battlefield permanent with a counter, an
    /// attached Equipment, or an attached Aura its controller controls.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub modified: bool,
    /// Card's mana value must be `min_mana_value` or greater ("with mana
    /// value 3 or greater"). Cards without a mana cost have mana value 0.
    pub min_mana_value: Option<u8>,
    /// "with mana value N or less".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_mana_value: Option<u8>,
}

// Every selector, target, trigger and effect frame embeds predicates, so a
// wider one slows search. Box a rare field, or pack a narrow one, instead.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<CardPredicate>() <= 240);

impl CardPredicate {
    pub fn is_default(&self) -> bool {
        self.card_type.is_none() && self.card_types_any.is_empty() && self.only_card_types()
    }

    /// Whether effective card types suffice to answer this predicate.
    pub fn only_card_types(&self) -> bool {
        self.subtype.is_none()
            && self.subtypes_any.is_empty()
            && self.any_of.is_empty()
            && self.none_of.is_empty()
            && self.colors_any.is_empty()
            && self.type_fields_only()
    }

    /// Whether card types, subtypes and colors suffice, including all alternatives and exclusions.
    pub fn only_types_subtypes_and_colors(&self) -> bool {
        self.type_fields_only()
            && self
                .any_of
                .iter()
                .chain(&self.none_of)
                .all(Self::only_types_subtypes_and_colors)
    }

    /// Return the subtype of the canonical subtype-only predicate.
    pub fn sole_subtype(&self) -> Option<&str> {
        self.subtype.as_deref().filter(|_| {
            self.card_type.is_none()
                && self.card_types_any.is_empty()
                && self.subtypes_any.is_empty()
                && self.any_of.is_empty()
                && self.none_of.is_empty()
                && self.colors_any.is_empty()
                && self.type_fields_only()
        })
    }

    fn type_fields_only(&self) -> bool {
        matches!(
            self,
            Self {
                source_relation: None,
                named: None,
                keyword: None,
                counters: CounterPresence::Unconstrained,
                in_combat: false,
                attacking_alone: false,
                blocking: false,
                blocked: false,
                token: false,
                with_counter: None,
                attacking: false,
                tapped: false,
                entered_this_turn: false,
                from_battlefield_this_turn: false,
                put_into_graveyard_this_turn: false,
                discarded_this_turn: false,
                warped: false,
                subtypes_any: _,
                colors_any: _,
                min_colors: None,
                has_mana_symbol: None,
                has_x_in_mana_cost: false,
                no_abilities: false,
                play_keyword: None,
                cast_with: None,
                even_mana_value: false,
                supertype: None,
                any_of: _,
                none_of: _,
                min_power: None,
                min_toughness: None,
                max_toughness: None,
                max_power_plus_toughness: None,
                toughness_greater_than_power: false,
                card_type: _,
                card_types_any: _,
                subtype: _,
                max_power: None,
                attacked_this_turn: false,
                dealt_damage_this_turn: false,
                has_dealt_damage_this_turn: false,
                counter_put_by_you_this_turn: None,
                crewed_source_this_turn: false,
                equipped: false,
                modified: false,
                min_mana_value: None,
                max_mana_value: None,
            }
        )
    }

    #[inline]
    pub fn matches_card_types(&self, has_type: impl Fn(CardType) -> bool) -> bool {
        self.card_type.is_none_or(&has_type)
            && (self.card_types_any.is_empty() || self.card_types_any.iter().copied().any(has_type))
    }

    /// Read the mana cost only when this atom is present.
    #[inline]
    pub fn matches_mana_symbols<'a>(
        &self,
        mana_cost: impl FnOnce() -> Option<&'a ManaCost>,
    ) -> bool {
        if !self.has_x_in_mana_cost && self.has_mana_symbol.is_none() {
            return true;
        }
        mana_cost().is_some_and(|cost| {
            (!self.has_x_in_mana_cost || cost.x > 0)
                && self
                    .has_mana_symbol
                    .is_none_or(|color| cost.symbols_of(&[color].into()) > 0)
        })
    }

    #[inline]
    pub(crate) fn matches_subtypes(&self, has_subtype: impl Fn(&str) -> bool) -> bool {
        self.subtype.as_deref().is_none_or(&has_subtype)
            && (self.subtypes_any.is_empty() || self.subtypes_any.iter().any(|s| has_subtype(s)))
    }

    pub fn card_type(card_type: CardType) -> Self {
        Self {
            card_type: Some(card_type),
            ..Self::default()
        }
    }

    pub fn land() -> Self {
        Self::card_type(CardType::Land)
    }

    /// Chainable: also requires this graveyard appearance was discarded this turn.
    pub fn discarded_this_turn(mut self) -> Self {
        self.discarded_this_turn = true;
        self
    }

    pub fn nonland() -> Self {
        Self::excluding(Self::land())
    }

    pub fn creature() -> Self {
        Self::card_type(CardType::Creature)
    }

    pub fn permanent() -> Self {
        Self {
            card_types_any: vec![
                CardType::Artifact,
                CardType::Battle,
                CardType::Creature,
                CardType::Enchantment,
                CardType::Land,
                CardType::Planeswalker,
            ],
            ..Self::default()
        }
    }

    pub fn creature_or_planeswalker() -> Self {
        Self {
            card_types_any: vec![CardType::Creature, CardType::Planeswalker],
            ..Default::default()
        }
    }

    pub fn instant_or_sorcery() -> Self {
        Self {
            card_types_any: vec![CardType::Instant, CardType::Sorcery],
            ..Self::default()
        }
    }

    /// "colorless": no color at all (CR 105.2c).
    pub fn colorless() -> Self {
        Self::excluding(Self {
            colors_any: Color::COLORS.to_vec(),
            ..Self::default()
        })
    }

    pub fn noncreature() -> Self {
        Self::excluding(Self::creature())
    }

    pub fn basic_land() -> Self {
        Self {
            card_type: Some(CardType::Land),
            supertype: Some("basic".into()),
            ..Self::default()
        }
    }

    pub fn nonbasic_land() -> Self {
        Self {
            card_type: Some(CardType::Land),
            ..Self::nonbasic()
        }
    }

    /// An Army creature, the permanents an amass chooses among (CR 701.47a).
    pub fn army_creature() -> Self {
        Self {
            subtype: Some("Army".into()),
            ..Self::creature()
        }
    }

    pub fn subtype(subtype: &str) -> Self {
        Self {
            subtype: Some(subtype.to_string()),
            ..Self::default()
        }
    }

    pub fn keyword(keyword: Keyword) -> Self {
        Self {
            keyword: Some(keyword),
            ..Self::default()
        }
    }

    pub fn supertype(supertype: &str) -> Self {
        Self {
            supertype: Some(supertype.into()),
            ..Self::default()
        }
    }

    pub fn token() -> Self {
        Self {
            token: true,
            ..Self::default()
        }
    }

    pub fn nontoken() -> Self {
        Self::excluding(Self::token())
    }

    pub fn nonbasic() -> Self {
        Self::excluding(Self::supertype("basic"))
    }

    pub fn nonlegendary() -> Self {
        Self::excluding(Self::supertype("legendary"))
    }

    pub fn excluding(excluded: Self) -> Self {
        Self::default().and_not(excluded)
    }

    pub fn and_not(mut self, excluded: Self) -> Self {
        self.none_of.push(excluded);
        self
    }

    pub fn with_source(mut self, relation: SourceRelation) -> Self {
        self.source_relation = Some(relation);
        self
    }

    pub fn namesake() -> Self {
        Self::default().with_source(SourceRelation::Namesake)
    }

    #[inline]
    fn any_child(&self, test: impl Fn(&Self) -> bool) -> bool {
        self.any_of.iter().any(&test) || self.none_of.iter().any(test)
    }

    /// Whether matching needs the asking ability's source object.
    #[inline]
    pub fn reads_source(&self) -> bool {
        self.source_relation.is_some()
            || self.counter_put_by_you_this_turn.is_some()
            || self.crewed_source_this_turn
            || self.any_child(Self::reads_source)
    }

    /// Whether matching compares power or toughness, here or in a nested
    /// predicate.
    #[inline]
    pub fn reads_pt(&self) -> bool {
        self.min_power.is_some()
            || self.min_toughness.is_some()
            || self.max_toughness.is_some()
            || self.max_power.is_some()
            || self.toughness_greater_than_power
            || self.max_power_plus_toughness.is_some()
            || matches!(
                self.source_relation,
                Some(SourceRelation::PowerGreaterThanSource | SourceRelation::PowerLessThanSource)
            )
            || self.any_child(Self::reads_pt)
    }

    #[inline]
    pub fn reads_abilities(&self) -> bool {
        self.no_abilities || self.any_child(Self::reads_abilities)
    }

    /// Whether matching reads what is attached to the permanent.
    #[inline]
    pub fn reads_equipped(&self) -> bool {
        self.equipped || self.any_child(Self::reads_equipped)
    }

    /// Whether matching reads counters and attachments (CR 700.9).
    #[inline]
    pub fn reads_modified(&self) -> bool {
        self.modified || self.any_child(Self::reads_modified)
    }

    #[inline]
    pub fn reads_graveyard_arrival(&self) -> bool {
        self.from_battlefield_this_turn
            || self.put_into_graveyard_this_turn
            || self.discarded_this_turn
            || self.any_child(Self::reads_graveyard_arrival)
    }

    /// Whether matching reads the object's colors, the only reading a global
    /// color addition (CR 613.1e) changes.
    #[inline]
    pub fn reads_colors(&self) -> bool {
        !self.colors_any.is_empty()
            || self.min_colors.is_some()
            || matches!(self.source_relation, Some(SourceRelation::ChosenColor))
            || self.any_child(Self::reads_colors)
    }

    #[inline]
    pub fn reads_warped(&self) -> bool {
        self.warped || self.any_child(Self::reads_warped)
    }

    #[inline]
    fn source_available(&self, source: Option<&PredicateSource<'_>>) -> bool {
        source.is_some() || !self.reads_source()
    }

    /// Check the source before short-circuiting. An unavailable source must
    /// fail the whole expression, even when only an excluded child needs it.
    pub fn matches(
        &self,
        source: Option<&PredicateSource<'_>>,
        matches_fields: impl Fn(&Self) -> bool,
    ) -> bool {
        let available = self.source_available(source);
        debug_assert!(
            available,
            "source-relative predicate needs a source: {self:?}"
        );
        available && self.matches_node(&matches_fields)
    }

    fn matches_node(&self, matches_fields: &impl Fn(&Self) -> bool) -> bool {
        let matches = |child: &Self| child.matches_node(matches_fields);
        matches_fields(self)
            && (self.any_of.is_empty() || self.any_of.iter().any(matches))
            && !self.none_of.iter().any(matches)
    }

    #[inline]
    pub fn matches_source_relation(
        &self,
        source: Option<&PredicateSource<'_>>,
        name: &str,
        has_color: impl FnOnce(Color) -> bool,
        has_subtype: impl FnOnce(&str) -> bool,
        has_type: impl Fn(CardType) -> bool,
        mana_value: impl FnOnce() -> u8,
        power: impl FnOnce() -> i32,
    ) -> bool {
        self.source_relation.is_none_or(|relation| {
            source.is_some_and(|source| {
                relation.matches(
                    source,
                    name,
                    has_color,
                    has_subtype,
                    has_type,
                    mana_value,
                    power,
                )
            })
        })
    }

    /// Whether matching compares mana value, here or in an alternative.
    #[inline]
    pub fn reads_mana_value(&self) -> bool {
        self.even_mana_value
            || matches!(
                self.source_relation,
                Some(
                    SourceRelation::ChosenParity
                        | SourceRelation::ManaValueEqualsChosenNumber
                        | SourceRelation::ManaValueAtMostSourcePower
                        | SourceRelation::ManaValueEqualsSourcePower
                )
            )
            || self.min_mana_value.is_some()
            || self.max_mana_value.is_some()
            || self.any_child(Self::reads_mana_value)
    }

    /// Whether an object named `name` satisfies `named` (CR 201.2).
    #[inline]
    pub fn accepts_name(&self, name: &str) -> bool {
        self.named
            .as_deref()
            .is_none_or(|named| !named.is_empty() && named == name)
    }

    /// Match the selected spell face using its printed power and mana value.
    pub fn matches_printed_spell(
        &self,
        spell: &PrintedCharacteristics,
        kind: ObjectKind,
        source: Option<&PredicateSource<'_>>,
        added_colors: u8,
    ) -> bool {
        self.matches_printing_with_source(
            spell,
            kind,
            spell.mana_cost.as_ref().map_or(0, |cost| cost.mana_value),
            (spell.power.unwrap_or(0), spell.toughness.unwrap_or(0)),
            None,
            false,
            source,
            added_colors,
        )
    }

    /// Match an off-battlefield appearance or retained printing, using
    /// contextual power, toughness (CR 604.3) and graveyard history when the
    /// caller has them.
    pub fn matches_printing_with_source(
        &self,
        object: &PrintedCharacteristics,
        kind: ObjectKind,
        mana_value: u8,
        (power, toughness): (i32, i32),
        arrival: Option<GraveyardArrival>,
        warped: bool,
        source: Option<&PredicateSource<'_>>,
        added_colors: u8,
    ) -> bool {
        let has_type = |ty| object.types.types.contains(&ty);
        // Colors a global color addition gives this object on top of its own
        // (CR 613.1e; Painter's Servant).
        let colors = OnceCell::new();
        let color_bits = || *colors.get_or_init(|| object.color_bits() | added_colors);
        let has_color = |color: Color| color_bits() & color.bit() != 0;
        self.matches(source, |p| {
            p.with_counter.is_none()
                && p.counters != CounterPresence::Present
                && !p.attacking
                && !p.attacking_alone
                && !p.blocking
                && !p.blocked
                && !p.attacked_this_turn
                && !p.dealt_damage_this_turn
                && !p.has_dealt_damage_this_turn
                && p.counter_put_by_you_this_turn.is_none()
                && !p.crewed_source_this_turn
                && !p.equipped
                && !p.modified
                && !p.tapped
                && !p.entered_this_turn
                && (!p.from_battlefield_this_turn || arrival == Some(GraveyardArrival::Battlefield))
                && (!p.put_into_graveyard_this_turn || arrival.is_some())
                && (!p.discarded_this_turn || arrival == Some(GraveyardArrival::Discarded))
                && (!p.warped || warped)
                && (!p.no_abilities || !object.has_abilities())
                && p.play_keyword.is_none_or(|k| object.has_play_keyword(k))
                && p.cast_with.is_none()
                && (!p.even_mana_value || mana_value.is_multiple_of(2))
                && p.keyword.is_none_or(|k| object.keywords.has(k))
                && p.min_toughness
                    .is_none_or(|min| toughness >= i32::from(min))
                && p.max_toughness
                    .is_none_or(|max| toughness <= i32::from(max))
                && (!p.toughness_greater_than_power || toughness > power)
                && p.max_power_plus_toughness
                    .is_none_or(|max| power + toughness <= i32::from(max))
                && p.accepts_name(&object.name)
                && (!p.token || kind == ObjectKind::Token)
                && p.matches_subtypes(|s| object.has_subtype(s))
                && (p.colors_any.is_empty() || p.colors_any.iter().copied().any(has_color))
                && p.min_colors
                    .is_none_or(|min| color_bits().count_ones() >= u32::from(min))
                && p.matches_mana_symbols(|| object.mana_cost.as_ref())
                && p.supertype
                    .as_ref()
                    .is_none_or(|s| object.supertypes.iter().any(|t| t.eq_ignore_ascii_case(s)))
                && p.matches_card_types(has_type)
                && p.min_power.is_none_or(|min| power >= min)
                && p.max_power.is_none_or(|max| power <= max)
                && p.min_mana_value.is_none_or(|min| mana_value >= min)
                && p.max_mana_value.is_none_or(|max| mana_value <= max)
                && p.matches_source_relation(
                    source,
                    &object.name,
                    has_color,
                    |s| object.has_subtype(s),
                    has_type,
                    || mana_value,
                    || power,
                )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{CardTypes, Keywords};

    fn matches(predicate: &CardPredicate, kind: ObjectKind, flying: bool) -> bool {
        let creature = PrintedCharacteristics {
            name: "Test creature".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Angel".into()],
            keywords: if flying {
                Keywords::of(&[Keyword::Flying])
            } else {
                Default::default()
            },
            ..Default::default()
        };
        predicate.matches_printed_spell(&creature, kind, None, 0)
    }

    #[test]
    fn printed_spell_predicates_share_printed_and_added_colors() {
        let printing = PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{U}")),
            ..Default::default()
        };
        let source = PredicateSource {
            name: "Painter's Servant",
            chosen: Some(&ValueChoice::Color(Color::Red)),
            exiled_name: None,
            exiled_card_types: None,
            legendary_name_you_control: None,
            power: None,
            controller: None,
            object: None,
        };
        let predicate = CardPredicate {
            colors_any: vec![Color::Red],
            min_colors: Some(2),
            ..CardPredicate::default().with_source(SourceRelation::ChosenColor)
        };
        let matches = |added| {
            predicate.matches_printed_spell(&printing, ObjectKind::Card, Some(&source), added)
        };
        assert!(matches(Color::Red.bit()));
        assert!(!matches(Color::Blue.bit()));
        assert!(!matches(Color::Green.bit()));
    }

    #[test]
    fn mana_symbol_predicate_counts_symbols_independently_of_color() {
        let predicate = CardPredicate {
            has_mana_symbol: Some(Color::Blue),
            ..Default::default()
        };
        assert!(!predicate.only_types_subtypes_and_colors());
        for (mana_cost, color_override, expected) in [
            (Some("{1}{U}"), Some(Default::default()), true),
            (Some("{R}"), Some([Color::Blue].into()), false),
            (Some("{U/R}"), None, true),
            (Some("{2/U}"), None, true),
            (Some("{U/P}"), None, true),
            (None, Some([Color::Blue].into()), false),
        ] {
            let printing = PrintedCharacteristics {
                mana_cost: mana_cost.map(ManaCost::parse),
                color_override,
                ..Default::default()
            };
            let blue_symbols = printing
                .mana_cost
                .as_ref()
                .map_or(0, |cost| cost.symbols_of(&[Color::Blue].into()));
            assert_eq!(blue_symbols > 0, expected, "{mana_cost:?}");
            assert_eq!(
                predicate.matches_printed_spell(&printing, ObjectKind::Card, None, 0),
                expected,
                "{mana_cost:?}"
            );
        }
    }

    #[test]
    fn predicate_negates_atoms_and_conjunctions_inside_alternatives() {
        let ground_creature =
            CardPredicate::creature().and_not(CardPredicate::keyword(Keyword::Flying));
        let token_angel = CardPredicate {
            token: true,
            ..CardPredicate::subtype("Angel")
        };
        let predicate = CardPredicate {
            any_of: vec![ground_creature, token_angel],
            ..CardPredicate::excluding(CardPredicate {
                token: true,
                keyword: Some(Keyword::Flying),
                ..Default::default()
            })
        };
        assert!(matches(&predicate, ObjectKind::Card, false));
        assert!(matches(&predicate, ObjectKind::Token, false));
        assert!(!matches(&predicate, ObjectKind::Card, true));
        assert!(!matches(&predicate, ObjectKind::Token, true));
    }

    #[test]
    fn predicate_namesake_and_entry_choice_have_distinct_absence_semantics() {
        let source = Some(PredicateSource {
            name: "",
            chosen: None,
            exiled_name: None,
            exiled_card_types: None,
            legendary_name_you_control: None,
            power: None,
            controller: None,
            object: None,
        });
        let printing = PrintedCharacteristics::default();
        let matches = |p: CardPredicate| {
            p.matches_printed_spell(&printing, ObjectKind::Card, source.as_ref(), 0)
        };
        assert!(!matches(CardPredicate::namesake()));
        let chosen = CardPredicate::default().with_source(SourceRelation::ChosenSubtype);
        assert!(!matches(chosen.clone()));
        assert!(matches(CardPredicate::excluding(chosen)));
    }

    #[test]
    fn predicate_graveyard_arrival_composes_in_alternatives_and_exclusions() {
        let predicate = CardPredicate {
            any_of: vec![
                CardPredicate {
                    put_into_graveyard_this_turn: true,
                    ..Default::default()
                },
                CardPredicate::token(),
            ],
            ..CardPredicate::excluding(CardPredicate {
                from_battlefield_this_turn: true,
                ..Default::default()
            })
        };
        let printing = PrintedCharacteristics::default();
        let matches = |arrival| {
            predicate.matches_printing_with_source(
                &printing,
                ObjectKind::Card,
                0,
                (0, 0),
                arrival,
                false,
                None,
                0,
            )
        };
        assert!(!matches(None));
        assert!(matches(Some(GraveyardArrival::Other)));
        assert!(matches(Some(GraveyardArrival::Discarded)));
        assert!(!matches(Some(GraveyardArrival::Battlefield)));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "source-relative predicate needs a source")]
    fn rules_predicate_checks_direct_source_before_other_fields() {
        matches(
            &CardPredicate {
                card_type: Some(CardType::Land),
                ..CardPredicate::namesake()
            },
            ObjectKind::Card,
            false,
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "source-relative predicate needs a source")]
    fn rules_predicate_checks_source_in_later_alternative() {
        matches(
            &CardPredicate {
                any_of: vec![CardPredicate::creature(), CardPredicate::namesake()],
                ..Default::default()
            },
            ObjectKind::Card,
            false,
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "source-relative predicate needs a source")]
    fn rules_predicate_checks_source_in_exclusion() {
        matches(
            &CardPredicate::excluding(CardPredicate::namesake()),
            ObjectKind::Card,
            false,
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "read only through Game::captured_selection_predicate")]
    fn land_type_relation_is_read_only_by_a_resolving_selection() {
        let land = PrintedCharacteristics {
            name: "Test land".into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: vec!["Forest".into()],
            ..Default::default()
        };
        let source = PredicateSource {
            name: "Asker",
            chosen: None,
            exiled_name: None,
            exiled_card_types: None,
            legendary_name_you_control: None,
            power: None,
            controller: None,
            object: None,
        };
        CardPredicate::default()
            .with_source(SourceRelation::SharesNoLandTypeWithYourLands)
            .matches_printed_spell(&land, ObjectKind::Card, Some(&source), 0);
    }

    #[test]
    fn predicate_rejects_missing_source_under_negation() {
        let excluded = CardPredicate::default().with_source(SourceRelation::ChosenSubtype);
        let predicate = CardPredicate::excluding(excluded);
        assert!(!predicate.source_available(None));
        assert!(predicate.source_available(Some(&PredicateSource {
            name: "",
            chosen: None,
            exiled_name: None,
            exiled_card_types: None,
            legendary_name_you_control: None,
            power: None,
            controller: None,
            object: None,
        })));
        if !cfg!(debug_assertions) {
            assert!(!matches(&predicate, ObjectKind::Card, false));
        }
    }
}
