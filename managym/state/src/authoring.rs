//! The authoring form of card definitions: strict JSON that is a second
//! serialization of the engine's own types.
//!
//! `#[derive(Authoring)]` maps each type to a [`Json`] tree, and `serde_json`
//! is the only parser. One rule each:
//!
//! - A field whose value is its default is omitted (`None`, `false`, zero,
//!   empty, and every `#[author(default)]` type's `Default`).
//!   `#[author(default = ...)]` names a default that depends on the owner.
//! - A unit variant is its name. A data variant is `{"Variant": payload}`, or,
//!   in an `#[author(tag = "...")]` enum, its fields beside the tag. A variant
//!   holding an empty `Option` is its name.
//! - `#[author(flatten)]` merges a struct field's keys into its parent.
//! - An unknown or duplicate key is an error naming its path, and so is
//!   `null`.
//!
//! `&'static str` fields are leaked on read, so only the build script and
//! tests compile this module.

use std::{collections::BTreeSet, fmt, sync::Arc};

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use smallvec::SmallVec;

use crate::{
    card::{
        CardType, CardTypes, Keyword, Keywords, ManaPaymentAssist, ManaPaymentAssists,
        PrintedCharacteristics,
    },
    mana::{Color, Mana, ManaClass, ManaCost, SpendPredicates},
    zone::{ZoneSet, ZoneType},
};

pub use managym_state_derive::Authoring;

mod rows;
pub use rows::{Authored, Definition};

/// A parsed or to-be-written JSON value. Objects keep their entries in order,
/// duplicates included, so a repeated key is reported rather than dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Json {
    Bool(bool),
    Int(i64),
    Str(String),
    Array(Vec<Json>),
    Object(Object),
}

pub type Object = Vec<(String, Json)>;

impl Json {
    pub fn str(text: impl Into<String>) -> Self {
        Self::Str(text.into())
    }

    pub fn parse(text: &str) -> Result<Self, AuthoringError> {
        serde_json::from_str(text).map_err(|error| AuthoringError {
            path: String::new(),
            message: error.to_string(),
        })
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Bool(_) => "a boolean",
            Self::Int(_) => "an integer",
            Self::Str(_) => "a string",
            Self::Array(_) => "an array",
            Self::Object(_) => "an object",
        }
    }

    /// The canonical layout: a value that fits within the line stays on it,
    /// and a longer array or object puts one entry on each line.
    pub fn pretty(&self) -> String {
        let mut out = String::new();
        self.layout(&mut out, 0, 0);
        out.push('\n');
        out
    }

    fn layout(&self, out: &mut String, indent: usize, used: usize) {
        const WIDTH: usize = 100;
        let flat = self.to_string();
        let entries: Vec<(Option<&str>, &Json)> = match self {
            Self::Array(items) => items.iter().map(|item| (None, item)).collect(),
            Self::Object(map) => map.iter().map(|(k, v)| (Some(k.as_str()), v)).collect(),
            _ => Vec::new(),
        };
        // The top-level array of a data file always puts one row per line.
        let top = indent == 0 && matches!(self, Self::Array(_));
        if entries.is_empty() || (!top && used + flat.len() <= WIDTH) {
            out.push_str(&flat);
            return;
        }
        let (open, close) = match self {
            Self::Array(_) => ('[', ']'),
            _ => ('{', '}'),
        };
        out.push(open);
        for (index, (key, value)) in entries.iter().enumerate() {
            out.push_str(if index == 0 { "\n" } else { ",\n" });
            out.extend(std::iter::repeat_n(' ', indent + 2));
            let mut prefix = String::new();
            if let Some(key) = key {
                prefix = format!("{}: ", Json::str(*key));
                out.push_str(&prefix);
            }
            value.layout(out, indent + 2, indent + 2 + prefix.len() + 1);
        }
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', indent));
        out.push(close);
    }
}

/// The one-line form: `{"a": 1, "b": []}`.
impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(value) => write!(f, "{value}"),
            Self::Int(value) => write!(f, "{value}"),
            Self::Str(text) => f.write_str(&serde_json::to_string(text).map_err(|_| fmt::Error)?),
            Self::Array(items) => {
                f.write_str("[")?;
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    item.fmt(f)?;
                }
                f.write_str("]")
            }
            Self::Object(map) => {
                f.write_str("{")?;
                for (index, (key, value)) in map.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{}: {value}", Json::str(key.as_str()))?;
                }
                f.write_str("}")
            }
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Tree;
        impl<'de> Visitor<'de> for Tree {
            type Value = Json;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a boolean, integer, string, array or object (omit a field rather than writing null)")
            }

            fn visit_bool<E>(self, value: bool) -> Result<Json, E> {
                Ok(Json::Bool(value))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Json, E> {
                Ok(Json::Int(value))
            }

            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Json, E> {
                i64::try_from(value).map(Json::Int).map_err(E::custom)
            }

            fn visit_str<E>(self, value: &str) -> Result<Json, E> {
                Ok(Json::str(value))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Json::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut entries = Object::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Json::Object(entries))
            }
        }
        deserializer.deserialize_any(Tree)
    }
}

/// Where in a value a read is.
#[derive(Default)]
pub struct Path(String);

impl Path {
    pub fn field<T>(&mut self, name: &str, read: impl FnOnce(&mut Self) -> T) -> T {
        let length = self.0.len();
        if length > 0 {
            self.0.push('.');
        }
        self.0.push_str(name);
        let out = read(self);
        self.0.truncate(length);
        out
    }

    pub fn index<T>(&mut self, index: usize, read: impl FnOnce(&mut Self) -> T) -> T {
        let length = self.0.len();
        self.0.push_str(&format!("[{index}]"));
        let out = read(self);
        self.0.truncate(length);
        out
    }

    pub fn error(&self, message: impl Into<String>) -> AuthoringError {
        AuthoringError {
            path: self.0.clone(),
            message: message.into(),
        }
    }

    pub fn expected(&self, wanted: &str, got: &Json) -> AuthoringError {
        self.error(format!("expected {wanted}, found {}", got.kind()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthoringError {
    pub path: String,
    pub message: String,
}

impl fmt::Display for AuthoringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.path.is_empty() {
            f.write_str(&self.message)
        } else {
            write!(f, "{}: {}", self.path, self.message)
        }
    }
}

impl std::error::Error for AuthoringError {}

/// The keys of an object being read. Each field takes its own; any left at
/// [`Fields::finish`] is unknown or repeated.
pub struct Fields {
    left: Vec<Option<(String, Json)>>,
    taken: Vec<String>,
}

impl Fields {
    pub fn new(value: Json, at: &Path) -> Result<Self, AuthoringError> {
        match value {
            Json::Object(entries) => Ok(Self {
                left: entries.into_iter().map(Some).collect(),
                taken: Vec::new(),
            }),
            other => Err(at.expected("an object", &other)),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.left.iter().flatten().any(|(key, _)| key == name)
    }

    pub fn remove(&mut self, name: &str) -> Option<Json> {
        let slot = self
            .left
            .iter_mut()
            .find(|slot| slot.as_ref().is_some_and(|(key, _)| key == name))?;
        let (key, value) = slot.take()?;
        self.taken.push(key);
        Some(value)
    }

    /// The field `name`, or its type's value when absent.
    pub fn take<T: Authoring>(&mut self, name: &str, at: &mut Path) -> Result<T, AuthoringError> {
        match self.remove(name) {
            Some(value) => at.field(name, |at| T::from_json(value, at)),
            None => T::absent().ok_or_else(|| at.error(format!("missing field \"{name}\""))),
        }
    }

    /// The field `name`, or `default` when absent.
    pub fn take_or<T: Authoring>(
        &mut self,
        name: &str,
        at: &mut Path,
        default: T,
    ) -> Result<T, AuthoringError> {
        match self.remove(name) {
            Some(value) => at.field(name, |at| T::from_json(value, at)),
            None => Ok(default),
        }
    }

    pub fn finish(self, at: &Path) -> Result<(), AuthoringError> {
        match self.left.into_iter().flatten().next() {
            None => Ok(()),
            Some((key, _)) if self.taken.contains(&key) => {
                Err(at.error(format!("duplicate field \"{key}\"")))
            }
            Some((key, _)) => Err(at.error(format!("unknown field \"{key}\""))),
        }
    }
}

/// The object keys a type writes, its flattened fields' included.
pub struct Keys {
    pub own: &'static [&'static str],
    pub flat: &'static [&'static Keys],
}

impl Keys {
    pub const NONE: Keys = Keys {
        own: &[],
        flat: &[],
    };

    pub const fn contains(&self, name: &str) -> bool {
        let mut i = 0;
        while i < self.own.len() {
            if same(self.own[i], name) {
                return true;
            }
            i += 1;
        }
        let mut i = 0;
        while i < self.flat.len() {
            if self.flat[i].contains(name) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether no key of `self` is also one of `other`.
    pub const fn disjoint(&self, other: &Keys) -> bool {
        let mut i = 0;
        while i < self.own.len() {
            if other.contains(self.own[i]) {
                return false;
            }
            i += 1;
        }
        let mut i = 0;
        while i < self.flat.len() {
            if !self.flat[i].disjoint(other) {
                return false;
            }
            i += 1;
        }
        true
    }
}

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

pub trait Authoring: Sized {
    /// A struct: its fields can sit beside a variant tag or a parent's fields.
    const MERGES: bool = false;
    const KEYS: Keys = Keys::NONE;

    fn to_json(&self) -> Json;

    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError>;

    /// The value an omitted field of this type holds, if one may be omitted.
    fn absent() -> Option<Self> {
        None
    }

    /// Whether the writer omits a field holding this value.
    fn is_author_default(&self) -> bool {
        false
    }

    /// Append a struct's fields; only [`Authoring::MERGES`] types have any.
    fn write_fields(&self, _out: &mut Object) {
        unreachable!("only structs merge their fields")
    }

    /// Read a struct's fields from keys it may share with its parent.
    fn take_fields(_fields: &mut Fields, _at: &mut Path) -> Result<Self, AuthoringError> {
        unreachable!("only structs merge their fields")
    }

    /// Read a whole value, such as one row of a data file.
    fn from_str(text: &str) -> Result<Self, AuthoringError> {
        Self::from_json(Json::parse(text)?, &mut Path::default())
    }
}

/// Append `name` unless `value` is its type's omitted value.
pub fn put<T: Authoring>(out: &mut Object, name: &str, value: &T) {
    if !value.is_author_default() {
        out.push((name.to_string(), value.to_json()));
    }
}

/// `{"name": payload}`.
pub fn variant(name: &str, payload: Json) -> Json {
    Json::Object(vec![(name.to_string(), payload)])
}

/// The only entry of a `{"Variant": payload}` object.
pub fn entry(value: Json, at: &Path) -> Result<(String, Json), AuthoringError> {
    match value {
        Json::Object(entries) if entries.len() == 1 => {
            Ok(entries.into_iter().next().expect("one entry"))
        }
        Json::Object(_) => Err(at.error("expected one variant")),
        other => Err(at.expected("a variant", &other)),
    }
}

/// The elements of an array of exactly `count`.
pub fn elements(value: Json, count: usize, at: &Path) -> Result<Vec<Json>, AuthoringError> {
    match value {
        Json::Array(items) if items.len() == count => Ok(items),
        Json::Array(items) => {
            Err(at.error(format!("expected {count} elements, found {}", items.len())))
        }
        other => Err(at.expected("an array", &other)),
    }
}

fn items<T: Authoring>(value: Json, at: &mut Path) -> Result<Vec<T>, AuthoringError> {
    match value {
        Json::Array(items) => items
            .into_iter()
            .enumerate()
            .map(|(i, item)| at.index(i, |at| T::from_json(item, at)))
            .collect(),
        other => Err(at.expected("an array", &other)),
    }
}

fn array<'a, T: Authoring + 'a>(values: impl IntoIterator<Item = &'a T>) -> Json {
    Json::Array(values.into_iter().map(T::to_json).collect())
}

macro_rules! integers {
    ($($ty:ty),+) => {$(
        impl Authoring for $ty {
            fn to_json(&self) -> Json {
                Json::Int(i64::try_from(*self).expect("authored integers fit i64"))
            }
            fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                match value {
                    Json::Int(n) => <$ty>::try_from(n)
                        .map_err(|_| at.error(format!("{n} is out of range"))),
                    other => Err(at.expected("an integer", &other)),
                }
            }
            fn absent() -> Option<Self> {
                Some(0)
            }
            fn is_author_default(&self) -> bool {
                *self == 0
            }
        }
    )+};
}

integers!(u8, u16, u32, u64, usize, i8, i16, i32, i64);

impl Authoring for bool {
    fn to_json(&self) -> Json {
        Json::Bool(*self)
    }
    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        match value {
            Json::Bool(b) => Ok(b),
            other => Err(at.expected("a boolean", &other)),
        }
    }
    fn absent() -> Option<Self> {
        Some(false)
    }
    fn is_author_default(&self) -> bool {
        !*self
    }
}

impl Authoring for String {
    fn to_json(&self) -> Json {
        Json::str(self.as_str())
    }
    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        match value {
            Json::Str(text) => Ok(text),
            other => Err(at.expected("a string", &other)),
        }
    }
    fn absent() -> Option<Self> {
        Some(String::new())
    }
    fn is_author_default(&self) -> bool {
        self.is_empty()
    }
}

macro_rules! text {
    ($($ty:ty => $make:expr),+ $(,)?) => {$(
        impl Authoring for $ty {
            fn to_json(&self) -> Json {
                Json::str(&**self)
            }
            fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                let make: fn(String) -> Self = $make;
                String::from_json(value, at).map(make)
            }
            fn absent() -> Option<Self> {
                let make: fn(String) -> Self = $make;
                Some(make(String::new()))
            }
            fn is_author_default(&self) -> bool {
                self.is_empty()
            }
        }
    )+};
}

text!(
    &'static str => |s| if s.is_empty() { "" } else { Box::leak(s.into_boxed_str()) },
    Arc<str> => Arc::from,
    Box<str> => String::into_boxed_str,
);

impl<T: Authoring> Authoring for Option<T> {
    fn to_json(&self) -> Json {
        self.as_ref().expect("an absent value is omitted").to_json()
    }
    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        T::from_json(value, at).map(Some)
    }
    fn absent() -> Option<Self> {
        Some(None)
    }
    fn is_author_default(&self) -> bool {
        self.is_none()
    }
}

macro_rules! pointers {
    ($($ptr:ident),+) => {$(
        impl<T: Authoring> Authoring for $ptr<T> {
            const MERGES: bool = T::MERGES;
            const KEYS: Keys = T::KEYS;
            fn to_json(&self) -> Json {
                (**self).to_json()
            }
            fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                T::from_json(value, at).map($ptr::new)
            }
            fn absent() -> Option<Self> {
                T::absent().map($ptr::new)
            }
            fn is_author_default(&self) -> bool {
                (**self).is_author_default()
            }
            fn write_fields(&self, out: &mut Object) {
                (**self).write_fields(out)
            }
            fn take_fields(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError> {
                T::take_fields(fields, at).map($ptr::new)
            }
        }
    )+};
}

pointers!(Box, Arc);

macro_rules! collections {
    ($(<$($g:ident $(: $bound:path)?),*> $ty:ty),+ $(,)?) => {$(
        impl<$($g: Authoring $(+ $bound)?),*> Authoring for $ty {
            fn to_json(&self) -> Json {
                array(self.iter())
            }
            fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                items(value, at).map(|items| items.into_iter().collect())
            }
            fn absent() -> Option<Self> {
                Some(std::iter::empty().collect())
            }
            fn is_author_default(&self) -> bool {
                self.is_empty()
            }
        }
    )+};
}

collections!(<T> Vec<T>, <T: Ord> BTreeSet<T>);

impl<T: Authoring, const N: usize> Authoring for [T; N] {
    fn to_json(&self) -> Json {
        array(self)
    }
    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        let values: Vec<T> = items(value, at)?;
        values
            .try_into()
            .map_err(|_| at.error(format!("expected {N} elements")))
    }
}

impl<A: smallvec::Array> Authoring for SmallVec<A>
where
    A::Item: Authoring,
{
    fn to_json(&self) -> Json {
        array(self.iter())
    }
    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        items(value, at).map(|items| items.into_iter().collect())
    }
    fn absent() -> Option<Self> {
        Some(SmallVec::new())
    }
    fn is_author_default(&self) -> bool {
        self.is_empty()
    }
}

impl<A: Authoring, B: Authoring> Authoring for (A, B) {
    fn to_json(&self) -> Json {
        Json::Array(vec![self.0.to_json(), self.1.to_json()])
    }
    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        let mut items = elements(value, 2, at)?.into_iter();
        Ok((
            at.index(0, |at| A::from_json(items.next().expect("two"), at))?,
            at.index(1, |at| B::from_json(items.next().expect("two"), at))?,
        ))
    }
}

impl Authoring for PrintedCharacteristics {
    const MERGES: bool = true;
    const KEYS: Keys = Keys {
        own: &[
            "name",
            "mana_cost",
            "color_override",
            "supertypes",
            "types",
            "subtypes",
            "power",
            "toughness",
            "loyalty",
            "keywords",
            "additional_costs",
            "alternative_costs",
            "mana_assists",
            "targeting",
            "spell_effects",
            "abilities",
            "activated_abilities",
            "mana_abilities",
            "triggered_mana_abilities",
            "statics",
            "replacement_effects",
            "inset",
            "text_box",
            "modal_back",
        ],
        flat: &[],
    };

    fn to_json(&self) -> Json {
        let mut out = Object::new();
        self.write_fields(&mut out);
        Json::Object(out)
    }

    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        let mut fields = Fields::new(value, at)?;
        let out = Self::take_fields(&mut fields, at)?;
        fields.finish(at)?;
        Ok(out)
    }

    fn absent() -> Option<Self> {
        None
    }

    /// In the order a card is read, which is not the struct's.
    fn write_fields(&self, out: &mut Object) {
        put(out, "name", &self.name);
        put(out, "mana_cost", &self.mana_cost);
        put(out, "color_override", &self.color_override);
        put(out, "supertypes", &self.supertypes);
        put(out, "types", &self.types);
        put(out, "subtypes", &self.subtypes);
        put(out, "power", &self.power);
        put(out, "toughness", &self.toughness);
        put(out, "loyalty", &self.loyalty);
        put(out, "keywords", &self.keywords);
        put(out, "additional_costs", &self.additional_costs);
        put(out, "alternative_costs", &self.alternative_costs);
        put(out, "mana_assists", &self.mana_assists);
        put(out, "targeting", &self.targeting);
        put(out, "spell_effects", &self.spell_effects);
        put(out, "abilities", &self.abilities);
        put(out, "activated_abilities", &self.activated_abilities);
        put(out, "mana_abilities", &self.mana_abilities);
        put(
            out,
            "triggered_mana_abilities",
            &self.triggered_mana_abilities,
        );
        put(out, "statics", &self.statics);
        put(out, "replacement_effects", &self.replacement_effects);
        put(out, "inset", &self.inset);
        put(out, "text_box", &self.text_box);
        put(out, "modal_back", &self.modal_back);
    }

    fn take_fields(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError> {
        Ok(Self {
            name: fields.take("name", at)?,
            mana_cost: fields.take("mana_cost", at)?,
            color_override: fields.take("color_override", at)?,
            supertypes: fields.take("supertypes", at)?,
            types: fields.take("types", at)?,
            subtypes: fields.take("subtypes", at)?,
            power: fields.take("power", at)?,
            toughness: fields.take("toughness", at)?,
            loyalty: fields.take("loyalty", at)?,
            keywords: fields.take("keywords", at)?,
            additional_costs: fields.take("additional_costs", at)?,
            alternative_costs: fields.take("alternative_costs", at)?,
            mana_assists: fields.take("mana_assists", at)?,
            targeting: fields.take("targeting", at)?,
            spell_effects: fields.take("spell_effects", at)?,
            abilities: fields.take("abilities", at)?,
            activated_abilities: fields.take("activated_abilities", at)?,
            mana_abilities: fields.take("mana_abilities", at)?,
            triggered_mana_abilities: fields.take("triggered_mana_abilities", at)?,
            statics: fields.take("statics", at)?,
            replacement_effects: fields.take("replacement_effects", at)?,
            inset: fields.take("inset", at)?,
            text_box: fields.take("text_box", at)?,
            modal_back: fields.take("modal_back", at)?,
        })
    }
}

/// `"{X}{2}{W/U}{R}"`; the cost of nothing is `"{0}"`.
fn write_mana_cost(cost: &ManaCost) -> String {
    let mut out = "{X}".repeat(usize::from(cost.x));
    let generic = cost.cost[Color::Generic as usize];
    if generic > 0 {
        out.push_str(&format!("{{{generic}}}"));
    }
    for &[first, second] in &cost.hybrid {
        out.push_str(&format!("{{{}/{}}}", symbol(first), symbol(second)));
    }
    for &color in cost.monocolored_hybrid() {
        out.push_str(&format!("{{2/{}}}", symbol(color)));
    }
    for color in SYMBOLS {
        for _ in 0..cost.phyrexian.get(color as usize).copied().unwrap_or(0) {
            out.push_str(&format!("{{{}/P}}", symbol(color)));
        }
    }
    for color in SYMBOLS {
        for _ in 0..cost.cost[color as usize] {
            out.push_str(&format!("{{{}}}", symbol(color)));
        }
    }
    if out.is_empty() {
        out.push_str("{0}");
    }
    out
}

const SYMBOLS: [Color; 6] = [
    Color::White,
    Color::Blue,
    Color::Black,
    Color::Red,
    Color::Green,
    Color::Colorless,
];

fn symbol(color: Color) -> char {
    match color {
        Color::White => 'W',
        Color::Blue => 'U',
        Color::Black => 'B',
        Color::Red => 'R',
        Color::Green => 'G',
        _ => 'C',
    }
}

fn color(text: &str) -> Option<Color> {
    SYMBOLS
        .into_iter()
        .find(|&color| text.len() == 1 && text.starts_with(symbol(color)))
}

/// The cost `text` writes, accepting only the form the writer emits.
fn parse_mana_cost(text: &str) -> Option<ManaCost> {
    let mut cost = ManaCost::default();
    let body = text.strip_prefix('{')?.strip_suffix('}')?;
    for pip in body.split("}{") {
        if pip == "X" {
            cost.x = cost.x.checked_add(1)?;
        } else if let Ok(generic) = pip.parse::<u8>() {
            cost.cost[Color::Generic as usize] = generic;
        } else if let Some(single) = color(pip) {
            let count = &mut cost.cost[single as usize];
            *count = count.checked_add(1)?;
        } else {
            match pip.split_once('/')? {
                ("2", right) => Arc::make_mut(cost.monocolored_hybrid.get_or_insert_default())
                    .push(color(right)?),
                (left, "P") => {
                    let count = cost.phyrexian.get_mut(color(left)? as usize)?;
                    *count = count.checked_add(1)?;
                }
                (left, right) => cost.hybrid.push([color(left)?, color(right)?]),
            }
        }
    }
    cost.update_mana_value();
    (write_mana_cost(&cost) == text).then_some(cost)
}

impl Authoring for ManaCost {
    fn to_json(&self) -> Json {
        Json::str(write_mana_cost(self))
    }

    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        let text = String::from_json(value, at)?;
        parse_mana_cost(&text).ok_or_else(|| {
            at.error(format!(
                "\"{text}\" is not a mana cost such as \"{{X}}{{2}}{{W/U}}{{R}}\""
            ))
        })
    }
}

/// Unrestricted mana as `"{R}{R}"`.
fn write_pool(amounts: &[u8; 6]) -> String {
    SYMBOLS
        .into_iter()
        .flat_map(|color| {
            std::iter::repeat_n(
                format!("{{{}}}", symbol(color)),
                usize::from(amounts[color as usize]),
            )
        })
        .collect()
}

fn read_pool(text: &str, at: &Path) -> Result<[u8; 6], AuthoringError> {
    let mut amounts = [0u8; 6];
    let pips = text
        .strip_prefix('{')
        .and_then(|text| text.strip_suffix('}'))
        .into_iter()
        .flat_map(|body| body.split("}{"));
    for pip in pips {
        if let Some(color) = color(pip) {
            amounts[color as usize] = amounts[color as usize].saturating_add(1);
        }
    }
    if write_pool(&amounts) == text {
        Ok(amounts)
    } else {
        Err(at.error(format!(
            "\"{text}\" is not mana such as \"{{W}}{{U}}{{C}}\""
        )))
    }
}

/// `"{R}{R}"`, or `{"mana": .., "classes": [[class, mana], ..]}` when some of
/// it is restricted or kept.
impl Authoring for Mana {
    fn to_json(&self) -> Json {
        let plain = Json::str(write_pool(&self.mana));
        let Some(classes) = &self.classes else {
            return plain;
        };
        let classes = classes
            .iter()
            .map(|(class, amounts)| {
                Json::Array(vec![class.to_json(), Json::str(write_pool(amounts))])
            })
            .collect();
        Json::Object(vec![
            ("mana".to_string(), plain),
            ("classes".to_string(), Json::Array(classes)),
        ])
    }

    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        match value {
            Json::Str(text) => Ok(Mana {
                mana: read_pool(&text, at)?,
                classes: None,
            }),
            value => {
                let mut fields = Fields::new(value, at)?;
                let mana: String = fields.take("mana", at)?;
                let classes: Vec<(ManaClass, String)> = fields.take("classes", at)?;
                fields.finish(at)?;
                if classes.is_empty() {
                    return Err(at.error("mana without classes is written as a string"));
                }
                let classes = classes
                    .into_iter()
                    .map(|(class, amounts)| Ok((class, read_pool(&amounts, at)?)))
                    .collect::<Result<Vec<_>, AuthoringError>>()?;
                Ok(Mana {
                    mana: read_pool(&mana, at)?,
                    classes: Some(Box::new(classes)),
                })
            }
        }
    }
}

/// A set written as the array of its members, in its own order.
macro_rules! sets {
    ($($set:ty, $member:ty, $build:expr);+ $(;)?) => {$(
        impl Authoring for $set {
            fn to_json(&self) -> Json {
                Json::Array(self.members().map(|member| member.to_json()).collect())
            }

            fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                let members = Vec::<$member>::from_json(value, at)?;
                let count = members.len();
                let build: fn(Vec<$member>) -> $set = $build;
                let set = build(members);
                if set.members().count() != count {
                    return Err(at.error("a member is listed twice"));
                }
                Ok(set)
            }

            fn absent() -> Option<Self> {
                Some(Self::default())
            }

            fn is_author_default(&self) -> bool {
                *self == Self::default()
            }
        }
    )+};
}

/// The members of a set type, as [`sets!`] writes them.
trait Members {
    type Member;
    fn members(&self) -> impl Iterator<Item = Self::Member>;
}

impl Members for CardTypes {
    type Member = CardType;
    fn members(&self) -> impl Iterator<Item = CardType> {
        self.types.iter().copied()
    }
}

impl Members for Keywords {
    type Member = Keyword;
    fn members(&self) -> impl Iterator<Item = Keyword> {
        self.iter()
    }
}

impl Members for ZoneSet {
    type Member = ZoneType;
    fn members(&self) -> impl Iterator<Item = ZoneType> {
        self.iter()
    }
}

impl Members for ManaPaymentAssists {
    type Member = ManaPaymentAssist;
    fn members(&self) -> impl Iterator<Item = ManaPaymentAssist> {
        self.iter()
    }
}

sets! {
    CardTypes, CardType, CardTypes::new;
    Keywords, Keyword, |members| Keywords::of(&members);
    ZoneSet, ZoneType, |members| ZoneSet::of(&members);
    ManaPaymentAssists, ManaPaymentAssist, ManaPaymentAssists::new;
}

impl Authoring for SpendPredicates {
    fn to_json(&self) -> Json {
        Json::Array(self.iter().map(Authoring::to_json).collect())
    }

    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        BTreeSet::from_json(value, at).map(SpendPredicates::new)
    }
}

#[cfg(test)]
mod tests;
