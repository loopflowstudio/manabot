//! Learning tokens derived from the engine's own card types.
//!
//! A card's or token's rules live once, in the [`PrintedCharacteristics`]
//! its set file writes, registered as an [`ObjectDefinition`] row.
//! The policy reads each definition as a token sequence produced by walking
//! that same value with a `serde` serializer, so every field, `Effect`,
//! `TriggerCondition` and keyword reaches the tokens without a second
//! vocabulary: adding a variant adds its tokens.
//!
//! Each definition contributes one *characteristics* span and one span per
//! program (each triggered, mana, triggered-mana and activated ability, plus
//! the spell). Identity and printed text (`key`, `scryfall_id`, `name`,
//! `text_box`) are never tokens. A created token's key (serialized as
//! `token_name`) becomes a definition reference to that token's row, and a double-faced card's
//! `back_face` one to its back face's row, so the policy reads that
//! definition in place.
//!
//! Token values are stable hashes of the Rust names (`"Effect::DealDamage"`,
//! `"amount"`, a subtype such as `"Ally"`); integers and booleans carry their
//! value. Rows are the pack's [`CardDefId`]s.
//!
//! Entry point: [`catalog_tokens`].

use std::{borrow::Cow, cell::RefCell, collections::HashMap};

use serde::ser::{self, Serialize};

use super::ContentError;
use crate::cards::content_pack::ContentPack;
use crate::state::{
    ability::Program,
    card::{
        ActivatedAbilityDefinition, CardDefId, ObjectDefinition, PrintedCharacteristics,
        QualityLeaf,
    },
    mana::SpendingContext,
};

/// What a token's value means. Numbering is part of the learning schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum TokenKind {
    /// Opening or closing a struct, variant body or list.
    Structure = 1,
    Field = 2,
    Variant = 3,
    Integer = 4,
    Boolean = 5,
    /// A string value: a subtype, supertype or other printed category.
    Text = 6,
    /// A reference to another definition row (a created token).
    DefinitionRef = 7,
    Null = 8,
    ProgramKind = 9,
}

pub(crate) fn quality_token(leaf: &QualityLeaf) -> (TokenKind, &str) {
    match leaf {
        QualityLeaf::Variant(name) => (TokenKind::Variant, name),
        QualityLeaf::Text(name) => (TokenKind::Text, name),
    }
}

impl TokenKind {
    /// The kind a written `u16` names; writers only ever store these values.
    #[doc(hidden)]
    pub fn of(kind: u16) -> Self {
        match kind {
            1 => Self::Structure,
            2 => Self::Field,
            3 => Self::Variant,
            4 => Self::Integer,
            5 => Self::Boolean,
            6 => Self::Text,
            7 => Self::DefinitionRef,
            8 => Self::Null,
            9 => Self::ProgramKind,
            other => unreachable!("unknown token kind {other}"),
        }
    }

    /// Whether policy admission accepts this token without looking up its value.
    #[doc(hidden)]
    pub fn is_numeric(self) -> bool {
        matches!(self, Self::Integer | Self::Boolean)
    }
}

/// Which part of a definition a program span encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ProgramKind {
    Triggered = 1,
    Mana = 2,
    TriggeredMana = 3,
    Activated = 4,
    Spell = 5,
}

/// One pack's token catalog in the flat layout the Python projection binds:
/// `definition_offsets[row]..[row + 1]` is a characteristics span;
/// `definition_program_rows[definition_program_offsets[row]..]` lists its
/// program spans in `program_offsets`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CatalogTokens {
    pub token_kind: Vec<u16>,
    pub token_value: Vec<i32>,
    pub definition_offsets: Vec<i32>,
    pub program_offsets: Vec<i32>,
    pub definition_program_offsets: Vec<i32>,
    pub definition_program_rows: Vec<i32>,
    pub definition_ref_source_tokens: Vec<i32>,
    pub definition_ref_target_rows: Vec<i32>,
}

/// Fields that name or print a card rather than describe its rules. (`key`
/// and `scryfall_id` are not serialized at all.)
const IDENTITY_FIELDS: [&str; 2] = ["name", "text_box"];

/// Fields encoded as their own program spans instead of characteristics.
const PROGRAM_FIELDS: [&str; 6] = [
    "abilities",
    "mana_abilities",
    "triggered_mana_abilities",
    "activated_abilities",
    "spell_effects",
    "targeting",
];

/// Stable token value for a Rust name or printed category.
pub fn name_value(name: &str) -> i32 {
    token_value(blake3::hash(name.as_bytes()))
}

/// Hash the same UTF-8 spelling as `name_value` without allocating a String.
pub(crate) fn name_value_fmt(name: std::fmt::Arguments<'_>) -> i32 {
    use std::io::Write;
    let mut hasher = blake3::Hasher::new();
    hasher
        .write_fmt(name)
        .expect("writing a name to an in-memory hash");
    token_value(hasher.finalize())
}

fn token_value(hash: blake3::Hash) -> i32 {
    let bytes = hash.as_bytes();
    (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) & 0x7fff_ffff) as i32
}

/// One definition's tokens, characteristics then programs, as `(kind, value)`.
/// Token names in its effects must name definitions in `pack`.
pub fn definition_tokens(
    definition: &ObjectDefinition,
    pack: &ContentPack,
) -> Result<Vec<(TokenKind, i32)>, ContentError> {
    let mut writer = TokenWriter::new(pack);
    writer.append_definition(definition)?;
    Ok(writer
        .into_rules_tokens()
        .into_iter()
        .map(|(kind, value)| (TokenKind::of(kind), value))
        .collect())
}

/// The effective cost and instructions in catalog form. Layers stamp payment
/// context and grant provenance onto a live ability; object references belong
/// in the viewer's joins, outside its text.
pub(crate) fn public_activation(
    ability: &ActivatedAbilityDefinition,
) -> ActivatedAbilityDefinition {
    let mut public = ability.clone();
    public.mana_cost.purpose = SpendingContext::Resolving;
    public.acquired = None;
    public
}

/// Serialize a resolved rules value with the same vocabulary as card programs.
pub fn rules_tokens<T: Serialize>(
    value: &T,
    pack: &ContentPack,
) -> Result<Vec<(u16, i32)>, ContentError> {
    let mut writer = TokenWriter::new(pack);
    writer.append_rules(value)?;
    Ok(writer.into_rules_tokens())
}

/// Serialize a definition for a caller that admits its own vocabulary.
#[doc(hidden)]
pub fn definition_tokens_unchecked(
    definition: &ObjectDefinition,
    pack: &ContentPack,
) -> Result<Vec<(u16, i32)>, ContentError> {
    let mut writer = TokenWriter::new(pack);
    writer.append_definition(definition)?;
    Ok(writer.tokens)
}

/// Serialize rules for a caller that admits its own vocabulary.
#[doc(hidden)]
pub fn rules_tokens_unchecked<T: Serialize>(
    value: &T,
    pack: &ContentPack,
) -> Result<Vec<(u16, i32)>, ContentError> {
    let mut writer = TokenWriter::new(pack);
    writer.append_rules(value)?;
    Ok(writer.tokens)
}

/// The token catalog of every definition in `pack`, rows in `CardDefId` order.
pub fn catalog_tokens(pack: &ContentPack) -> Result<CatalogTokens, ContentError> {
    let mut out = CatalogTokens::default();
    let mut programs: Vec<Span> = Vec::new();
    let mut definition_programs: Vec<Vec<i32>> = Vec::new();

    out.definition_offsets.push(0);
    for (_, definition) in pack.definition_entries() {
        let mut writer = TokenWriter::new(pack);
        definition.serialize(&mut writer)?;
        append(&mut out, writer.span());
        out.definition_offsets.push(out.token_kind.len() as i32);

        let mut rows = Vec::new();
        for (kind, tokens) in definition_programs_of(definition, pack)? {
            rows.push(programs.len() as i32);
            let mut span = TokenWriter::new(pack);
            span.push(TokenKind::ProgramKind, kind as i32);
            span.extend(tokens);
            programs.push(span.span());
        }
        definition_programs.push(rows);
    }

    out.program_offsets.push(out.token_kind.len() as i32);
    for span in programs {
        append(&mut out, span);
        out.program_offsets.push(out.token_kind.len() as i32);
    }
    out.definition_program_offsets.push(0);
    for rows in definition_programs {
        out.definition_program_rows.extend(rows);
        out.definition_program_offsets
            .push(out.definition_program_rows.len() as i32);
    }
    Ok(out)
}

/// A written token stream: `(kind, value)` exactly as the policy reads them,
/// plus the positions of its definition references and their target rows, so
/// the catalog can join created tokens and back faces.
struct Span {
    tokens: Vec<(u16, i32)>,
    references: Vec<(usize, i32)>,
}

fn append(out: &mut CatalogTokens, span: Span) {
    let offset = out.token_kind.len();
    for (index, row) in span.references {
        out.definition_ref_source_tokens
            .push((offset + index) as i32);
        out.definition_ref_target_rows.push(row);
    }
    for (kind, value) in span.tokens {
        out.token_kind.push(kind);
        out.token_value.push(value);
    }
}

/// The spell's resolution, targeting clauses included.
#[derive(serde::Serialize)]
struct SpellProgram<'a> {
    effects: &'a Program,
}

fn definition_programs_of(
    definition: &PrintedCharacteristics,
    pack: &ContentPack,
) -> Result<Vec<(ProgramKind, Span)>, ContentError> {
    fn tokens<T: Serialize>(value: &T, pack: &ContentPack) -> Result<Span, ContentError> {
        let mut writer = TokenWriter::new(pack);
        value.serialize(&mut writer)?;
        Ok(writer.span())
    }
    let mut out = Vec::new();
    for ability in &definition.abilities {
        out.push((ProgramKind::Triggered, tokens(ability, pack)?));
    }
    for ability in &definition.mana_abilities {
        out.push((ProgramKind::Mana, tokens(ability, pack)?));
    }
    for ability in &definition.triggered_mana_abilities {
        out.push((ProgramKind::TriggeredMana, tokens(ability, pack)?));
    }
    for ability in &definition.activated_abilities {
        out.push((ProgramKind::Activated, tokens(ability, pack)?));
    }
    if !definition.spell_effects.is_empty() {
        let spell = SpellProgram {
            effects: &definition.spell_effects,
        };
        out.push((ProgramKind::Spell, tokens(&spell, pack)?));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The serializer.

/// Fields whose strings name a card or face (a back face, a meld partner, the
/// meld pair and its result). They are written as definition references, so a
/// printed name never reaches the policy as text.
const CARD_NAME_FIELDS: [&str; 4] = ["back_face", "partner", "fronts", "result"];

enum StringField {
    Named(&'static str),
    ChosenCardName,
}

/// Schema names are fixed by the serializer. Runtime string values and
/// definition references depend on the value and the content pack.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TokenPath {
    Name(&'static str),
    Variant(&'static str, &'static str),
    Close(&'static str, Option<&'static str>),
}

impl TokenPath {
    fn spelling(self) -> Cow<'static, str> {
        match self {
            Self::Name(name) => name.into(),
            Self::Variant(name, variant) => format!("{name}::{variant}").into(),
            Self::Close(name, None) => format!("/{name}").into(),
            Self::Close(name, Some(variant)) => format!("/{name}::{variant}").into(),
        }
    }

    fn value(self) -> i32 {
        thread_local! {
            static VALUES: RefCell<HashMap<TokenPath, i32>> = RefCell::default();
        }
        let value = VALUES.with_borrow_mut(|values| {
            *values
                .entry(self)
                .or_insert_with(|| name_value(&self.spelling()))
        });
        debug_assert_eq!(value, name_value(&self.spelling()));
        value
    }
}

/// Writes tokens in their final `(kind, value)` form.
pub(crate) struct TokenWriter<'p, N = ()> {
    names: N,
    pack: &'p ContentPack,
    tokens: Vec<(u16, i32)>,
    /// Positions of definition reference tokens and their target rows.
    references: Vec<(usize, i32)>,
    /// Context for strings that denote definition references or chosen names.
    field: Option<StringField>,
    /// Depth of nested structs; the top-level row (serialized as
    /// `CardDefinition`) is depth 1.
    depth: usize,
    /// Writing the number inside a `CardDefId`, whose `ANONYMOUS` value (a
    /// face-down object's absent definition) is written as `Null`.
    in_definition_id: bool,
}

impl<'p> TokenWriter<'p> {
    pub(crate) fn new(pack: &'p ContentPack) -> Self {
        Self::with_names(pack, ())
    }
}

pub(crate) trait TokenNames {
    fn record(&mut self, kind: TokenKind, name: impl FnOnce() -> String);
}

impl TokenNames for () {
    #[inline]
    fn record(&mut self, _: TokenKind, _: impl FnOnce() -> String) {}
}

impl TokenNames for Vec<(TokenKind, String)> {
    fn record(&mut self, kind: TokenKind, name: impl FnOnce() -> String) {
        self.push((kind, name()));
    }
}

/// Discover names through the same Serde path as runtime projection, before
/// the vocabulary exists. The ordinary writer's name sink is a zero-sized no-op.
pub(crate) fn rules_token_names<T: Serialize>(
    value: &T,
    pack: &ContentPack,
) -> Result<Vec<(TokenKind, String)>, ContentError> {
    let mut writer = TokenWriter::with_names(pack, Vec::new());
    writer.append_rules(value)?;
    Ok(writer.names)
}

impl<'p, N: TokenNames> TokenWriter<'p, N> {
    fn with_names(pack: &'p ContentPack, names: N) -> Self {
        Self {
            names,
            pack,
            tokens: Vec::new(),
            references: Vec::new(),
            field: None,
            depth: 0,
            in_definition_id: false,
        }
    }

    /// Append to one retained-program stream without allocating a writer per field.
    pub(crate) fn append_rules<T: Serialize>(&mut self, value: &T) -> Result<(), ContentError> {
        value.serialize(self)
    }

    /// Append a complete rules value already encoded with this writer's pack.
    pub(crate) fn append_rules_tokens(&mut self, tokens: &[(u16, i32)]) {
        self.tokens.extend_from_slice(tokens);
    }

    fn field_value<T: ?Sized + Serialize>(
        &mut self,
        field: StringField,
        value: &T,
    ) -> Result<(), ContentError> {
        let outer = self.field.replace(field);
        let written = value.serialize(&mut *self);
        self.field = outer;
        written
    }

    pub(crate) fn append_definition(
        &mut self,
        definition: &ObjectDefinition,
    ) -> Result<(), ContentError> {
        definition.serialize(&mut *self)?;
        for (kind, span) in definition_programs_of(definition, self.pack)? {
            self.push(TokenKind::ProgramKind, kind as i32);
            self.extend(span);
        }
        Ok(())
    }

    pub(crate) fn into_rules_tokens(self) -> Vec<(u16, i32)> {
        #[cfg(debug_assertions)]
        if std::ptr::eq(self.pack, super::content_pack::default_content_pack()) {
            let missing = crate::agent::record_vocabulary::missing_program_tokens(&self.tokens);
            if !missing.is_empty() {
                let pairs = missing
                    .iter()
                    .map(|&(kind, value)| format!("({kind}, 0x{:08x})", value as u32))
                    .collect::<Vec<_>>()
                    .join(", ");
                panic!("runtime program tokens outside the policy vocabulary: {pairs}");
            }
        }
        self.tokens
    }

    fn span(self) -> Span {
        Span {
            tokens: self.tokens,
            references: self.references,
        }
    }

    fn extend(&mut self, span: Span) {
        let offset = self.tokens.len();
        self.references.extend(
            span.references
                .into_iter()
                .map(|(index, row)| (offset + index, row)),
        );
        self.tokens.extend(span.tokens);
    }

    fn push(&mut self, kind: TokenKind, value: i32) {
        self.tokens.push((kind as u16, value));
    }

    fn named(&mut self, kind: TokenKind, path: TokenPath) {
        self.names.record(kind, || path.spelling().into_owned());
        self.push(kind, path.value());
    }

    pub(crate) fn append_static_text(&mut self, text: &'static str) {
        self.named(TokenKind::Text, TokenPath::Name(text));
    }

    fn open(&mut self, name: &'static str) {
        self.named(TokenKind::Structure, TokenPath::Name(name));
    }

    fn variant(&mut self, name: &'static str, variant: &'static str) {
        self.named(TokenKind::Variant, TokenPath::Variant(name, variant));
    }

    fn close(&mut self, name: &'static str, variant: Option<&'static str>) {
        self.named(TokenKind::Structure, TokenPath::Close(name, variant));
    }

    fn integer(&mut self, value: i64) -> Result<(), ContentError> {
        let value = i32::try_from(value)
            .map_err(|_| ContentError(format!("integer {value} exceeds i32")))?;
        self.push(TokenKind::Integer, value);
        Ok(())
    }
}

impl ser::Error for ContentError {
    fn custom<T: std::fmt::Display>(message: T) -> Self {
        ContentError(message.to_string())
    }
}

fn unsupported<T>(what: &str) -> Result<T, ContentError> {
    Err(ContentError(format!(
        "learning tokens do not encode {what}"
    )))
}

impl<'a, 'p, N: TokenNames> ser::Serializer for &'a mut TokenWriter<'p, N> {
    type Ok = ();
    type Error = ContentError;
    type SerializeSeq = Compound<'a, 'p, N>;
    type SerializeTuple = Compound<'a, 'p, N>;
    type SerializeTupleStruct = Compound<'a, 'p, N>;
    type SerializeTupleVariant = Compound<'a, 'p, N>;
    type SerializeMap = Compound<'a, 'p, N>;
    type SerializeStruct = Compound<'a, 'p, N>;
    type SerializeStructVariant = Compound<'a, 'p, N>;

    fn serialize_bool(self, value: bool) -> Result<(), ContentError> {
        self.push(TokenKind::Boolean, i32::from(value));
        Ok(())
    }
    fn serialize_i8(self, value: i8) -> Result<(), ContentError> {
        self.integer(value.into())
    }
    fn serialize_i16(self, value: i16) -> Result<(), ContentError> {
        self.integer(value.into())
    }
    fn serialize_i32(self, value: i32) -> Result<(), ContentError> {
        self.integer(value.into())
    }
    fn serialize_i64(self, value: i64) -> Result<(), ContentError> {
        self.integer(value)
    }
    fn serialize_u8(self, value: u8) -> Result<(), ContentError> {
        self.integer(value.into())
    }
    fn serialize_u16(self, value: u16) -> Result<(), ContentError> {
        self.integer(value.into())
    }
    fn serialize_u32(self, value: u32) -> Result<(), ContentError> {
        if self.in_definition_id && value == CardDefId::ANONYMOUS.0 {
            self.push(TokenKind::Null, 0);
            return Ok(());
        }
        self.integer(value.into())
    }
    fn serialize_u64(self, value: u64) -> Result<(), ContentError> {
        self.integer(i64::try_from(value).unwrap_or(i64::MAX))
    }
    fn serialize_f32(self, _: f32) -> Result<(), ContentError> {
        unsupported("floating point")
    }
    fn serialize_f64(self, _: f64) -> Result<(), ContentError> {
        unsupported("floating point")
    }
    fn serialize_char(self, _: char) -> Result<(), ContentError> {
        unsupported("characters")
    }
    fn serialize_str(self, value: &str) -> Result<(), ContentError> {
        let reference = match self.field {
            Some(StringField::ChosenCardName) if self.pack.catalog_name(value).is_none() => {
                return self.serialize_none();
            }
            Some(StringField::Named("emblem_key")) => Some(self.pack.emblem_id(value)),
            Some(StringField::Named("token_name")) => Some(self.pack.token_id(value)),
            Some(StringField::Named(field)) if CARD_NAME_FIELDS.contains(&field) => {
                Some(self.pack.definition_id(value))
            }
            // "named [name]" compares names (CR 201.2); a name that is a card
            // in the pack is that card's reference, any other name stays text.
            Some(StringField::Named("named")) => self.pack.definition_id(value).map(Some),
            _ => None,
        };
        if let Some(row) = reference {
            let row = row.ok_or_else(|| ContentError(format!("{value:?} is not in the pack")))?;
            let CardDefId(row) = row;
            self.references.push((self.tokens.len(), row as i32));
            self.push(TokenKind::DefinitionRef, row as i32);
        } else {
            self.names.record(TokenKind::Text, || value.to_owned());
            self.push(TokenKind::Text, name_value(value));
        }
        Ok(())
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), ContentError> {
        unsupported("bytes")
    }
    fn serialize_none(self) -> Result<(), ContentError> {
        self.push(TokenKind::Null, 0);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), ContentError> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), ContentError> {
        self.push(TokenKind::Null, 0);
        Ok(())
    }
    fn serialize_unit_struct(self, name: &'static str) -> Result<(), ContentError> {
        self.open(name);
        self.close(name, None);
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        name: &'static str,
        _: u32,
        variant: &'static str,
    ) -> Result<(), ContentError> {
        self.variant(name, variant);
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<(), ContentError> {
        self.open(name);
        let outer = std::mem::replace(&mut self.in_definition_id, name == "CardDefId");
        let written = value.serialize(&mut *self);
        self.in_definition_id = outer;
        written?;
        self.close(name, None);
        Ok(())
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), ContentError> {
        self.variant(name, variant);
        if (name, variant) == ("EntryChoice", "CardName") {
            self.field_value(StringField::ChosenCardName, value)?;
        } else if (name, variant) == ("TokenReplacement", "token_name") {
            self.field_value(StringField::Named("token_name"), value)?;
        } else if (name, variant) == ("Modification", "SetName") {
            self.field_value(StringField::Named("named"), value)?;
        } else {
            value.serialize(&mut *self)?;
        }
        self.close(name, Some(variant));
        Ok(())
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Compound<'a, 'p, N>, ContentError> {
        self.open("[");
        Ok(Compound::new(self, "[", None, false))
    }
    fn serialize_tuple(self, _: usize) -> Result<Compound<'a, 'p, N>, ContentError> {
        self.open("[");
        Ok(Compound::new(self, "[", None, false))
    }
    fn serialize_tuple_struct(
        self,
        name: &'static str,
        _: usize,
    ) -> Result<Compound<'a, 'p, N>, ContentError> {
        self.open(name);
        Ok(Compound::new(self, name, None, false))
    }
    fn serialize_tuple_variant(
        self,
        name: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Compound<'a, 'p, N>, ContentError> {
        self.variant(name, variant);
        Ok(Compound::new(self, name, Some(variant), false))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Compound<'a, 'p, N>, ContentError> {
        unsupported("maps")
    }
    fn serialize_struct(
        self,
        name: &'static str,
        _: usize,
    ) -> Result<Compound<'a, 'p, N>, ContentError> {
        // A modal variant already delimits these fields. Keep the printed
        // program identical when a spell or trigger still chooses one mode.
        if name != "Modes" {
            self.open(name);
        }
        self.depth += 1;
        let top = self.depth == 1 && name == "CardDefinition";
        Ok(Compound::new(self, name, None, top))
    }
    fn serialize_struct_variant(
        self,
        name: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Compound<'a, 'p, N>, ContentError> {
        self.variant(name, variant);
        self.depth += 1;
        Ok(Compound::new(self, name, Some(variant), false))
    }
}

pub(crate) struct Compound<'a, 'p, N> {
    writer: &'a mut TokenWriter<'p, N>,
    name: &'static str,
    variant: Option<&'static str>,
    /// The definition's own struct: identity and program fields are skipped.
    definition: bool,
}

impl<'a, 'p, N: TokenNames> Compound<'a, 'p, N> {
    fn new(
        writer: &'a mut TokenWriter<'p, N>,
        name: &'static str,
        variant: Option<&'static str>,
        definition: bool,
    ) -> Self {
        Self {
            writer,
            name,
            variant,
            definition,
        }
    }

    fn element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ContentError> {
        // A fixed array of card names (a meld pair's `fronts`) keeps its field.
        let field = self.writer.field.take_if(
            |field| !matches!(field, StringField::Named(name) if CARD_NAME_FIELDS.contains(name)),
        );
        value.serialize(&mut *self.writer)?;
        if field.is_some() {
            self.writer.field = field;
        }
        Ok(())
    }

    fn field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), ContentError> {
        if (self.name == "CardDefinition" && IDENTITY_FIELDS.contains(&key))
            || (self.definition && PROGRAM_FIELDS.contains(&key))
        {
            return Ok(());
        }
        self.writer.named(TokenKind::Field, TokenPath::Name(key));
        let field = match (self.name, self.variant, key) {
            ("Effect", Some("ExileNamed"), "name") => StringField::ChosenCardName,
            _ => StringField::Named(key),
        };
        self.writer.field_value(field, value)
    }

    fn end_struct(self) -> Result<(), ContentError> {
        self.writer.depth -= 1;
        if self.name != "Modes" {
            self.writer.close(self.name, self.variant);
        }
        Ok(())
    }

    fn end(self) -> Result<(), ContentError> {
        self.writer.close(self.name, self.variant);
        Ok(())
    }
}

impl<N: TokenNames> ser::SerializeSeq for Compound<'_, '_, N> {
    type Ok = ();
    type Error = ContentError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ContentError> {
        // List elements keep the enclosing field, so a `Vec<String>` of
        // token names would still resolve; no current field nests that way.
        value.serialize(&mut *self.writer)
    }
    fn end(self) -> Result<(), ContentError> {
        Compound::end(self)
    }
}

impl<N: TokenNames> ser::SerializeTuple for Compound<'_, '_, N> {
    type Ok = ();
    type Error = ContentError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ContentError> {
        self.element(value)
    }
    fn end(self) -> Result<(), ContentError> {
        Compound::end(self)
    }
}

impl<N: TokenNames> ser::SerializeTupleStruct for Compound<'_, '_, N> {
    type Ok = ();
    type Error = ContentError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ContentError> {
        self.element(value)
    }
    fn end(self) -> Result<(), ContentError> {
        Compound::end(self)
    }
}

impl<N: TokenNames> ser::SerializeTupleVariant for Compound<'_, '_, N> {
    type Ok = ();
    type Error = ContentError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ContentError> {
        self.element(value)
    }
    fn end(self) -> Result<(), ContentError> {
        Compound::end(self)
    }
}

impl<N: TokenNames> ser::SerializeMap for Compound<'_, '_, N> {
    type Ok = ();
    type Error = ContentError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), ContentError> {
        unsupported("maps")
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), ContentError> {
        unsupported("maps")
    }
    fn end(self) -> Result<(), ContentError> {
        unsupported("maps")
    }
}

impl<N: TokenNames> ser::SerializeStruct for Compound<'_, '_, N> {
    type Ok = ();
    type Error = ContentError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), ContentError> {
        self.field(key, value)
    }
    fn end(self) -> Result<(), ContentError> {
        self.end_struct()
    }
}

impl<N: TokenNames> ser::SerializeStructVariant for Compound<'_, '_, N> {
    type Ok = ();
    type Error = ContentError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), ContentError> {
        self.field(key, value)
    }
    fn end(self) -> Result<(), ContentError> {
        self.end_struct()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::content_pack::default_content_pack;
    use crate::state::ability::Effect;
    use crate::state::ability::{Aggregate, EffectValue, HistoryTurn, PlayerSelector, TurnCount};

    #[test]
    fn formatted_names_match_the_single_string_token() {
        for suffix in ["charge", "", "Æther", &"x".repeat(1024)] {
            assert_eq!(
                name_value_fmt(format_args!("CounterKind::{suffix}")),
                name_value(&format!("CounterKind::{suffix}"))
            );
        }
        let color = crate::state::mana::Color::Blue;
        assert_eq!(
            name_value_fmt(format_args!("Color::{color:?}")),
            name_value("Color::Blue")
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "(2, 0xffffffff), (8, 0x00000001)")]
    fn runtime_token_guard_reports_all_unknown_pairs() {
        let mut writer = TokenWriter::new(default_content_pack());
        writer.push(TokenKind::Field, -1);
        writer.push(TokenKind::Integer, -1);
        writer.push(TokenKind::Null, 1);
        writer.into_rules_tokens();
    }

    #[test]
    fn learning_schema_numbers_the_engine_kinds() {
        let schema: serde_json::Value = serde_json::from_str(include_str!(
            "../../../content/semantic/current/learning_schema.json"
        ))
        .unwrap();
        let kinds = [
            ("structure", TokenKind::Structure),
            ("field", TokenKind::Field),
            ("variant", TokenKind::Variant),
            ("integer", TokenKind::Integer),
            ("boolean", TokenKind::Boolean),
            ("text", TokenKind::Text),
            ("definition_ref", TokenKind::DefinitionRef),
            ("null", TokenKind::Null),
            ("program_kind", TokenKind::ProgramKind),
        ];
        for (name, kind) in kinds {
            assert_eq!(schema["token_kinds"][name], kind as u16, "{name}");
        }
        let programs = [
            ("triggered", ProgramKind::Triggered),
            ("mana", ProgramKind::Mana),
            ("triggered_mana", ProgramKind::TriggeredMana),
            ("activated", ProgramKind::Activated),
            ("spell", ProgramKind::Spell),
        ];
        for (name, kind) in programs {
            assert_eq!(schema["program_kinds"][name], kind as i32, "{name}");
        }
    }

    #[test]
    fn retained_rules_tokens_preserve_created_definition_identity() {
        let pack = default_content_pack();
        let food = rules_tokens(&Effect::create_tokens("token.food", 1), pack).unwrap();
        let ally = rules_tokens(&Effect::create_tokens("token.ally", 1), pack).unwrap();
        assert_ne!(food, ally);
        for (key, tokens) in [("token.food", food), ("token.ally", ally)] {
            assert!(tokens.contains(&(
                TokenKind::DefinitionRef as u16,
                pack.token_id(key).unwrap().0 as i32
            )));
        }
    }

    #[test]
    fn default_turn_history_keeps_two_field_program_tokens() {
        let current = EffectValue::TurnHistory {
            who: PlayerSelector::You,
            count: TurnCount::SpellsCast,
            turn: HistoryTurn::ThisTurn,
            aggregate: Aggregate::Sum,
        };
        let pack = default_content_pack();
        use TokenKind::{Field, Structure, Variant};
        let expected = [
            (Structure, "["),
            (Variant, "EffectValue::TurnHistory"),
            (Field, "who"),
            (Variant, "PlayerSelector::You"),
            (Field, "count"),
            (Variant, "TurnCount::SpellsCast"),
            (Structure, "/EffectValue::TurnHistory"),
            (Structure, "/["),
        ]
        .map(|(kind, name)| (kind as u16, name_value(name)));
        let program = std::slice::from_ref(&current);
        assert_eq!(rules_tokens(&program, pack).unwrap(), expected);
        let saved = serde_json::json!({"TurnHistory": {"who": "You", "count": "SpellsCast"}});
        assert_eq!(serde_json::to_value(&current).unwrap(), saved);
        assert_eq!(
            serde_json::from_value::<EffectValue>(saved).unwrap(),
            current
        );
    }

    #[test]
    fn default_catalog_spans_every_definition_and_resolves_token_references() {
        let pack = default_content_pack();
        let catalog = catalog_tokens(pack).unwrap();
        assert_eq!(catalog.definition_offsets.len(), pack.len() + 1);
        assert_eq!(
            catalog.definition_ref_source_tokens.len(),
            catalog.definition_ref_target_rows.len()
        );
        for (&source, &row) in catalog
            .definition_ref_source_tokens
            .iter()
            .zip(&catalog.definition_ref_target_rows)
        {
            assert_eq!(
                catalog.token_kind[source as usize],
                TokenKind::DefinitionRef as u16
            );
            // A created token, a double-faced card's back face, or a named
            // card or face (a meld pair and its result name one another).
            assert!(pack.definition(CardDefId(row as u32)).is_some());
        }
    }

    #[test]
    fn card_names_in_programs_are_definition_references_never_text() {
        let pack = default_content_pack();
        let catalog = catalog_tokens(pack).unwrap();
        let text: std::collections::HashSet<i32> = catalog
            .token_kind
            .iter()
            .zip(&catalog.token_value)
            .filter(|(kind, _)| **kind == TokenKind::Text as u16)
            .map(|(_, value)| *value)
            .collect();
        for definition in pack.definitions() {
            let name = &definition.printed.name;
            // Single-word names such as "Ally" are also printed subtypes.
            if name.contains(' ') {
                assert!(!text.contains(&name_value(name)), "{name}");
            }
        }
        let ragnarok = pack.definition_id("Ragnarok, Divine Deliverance").unwrap();
        assert!(catalog
            .definition_ref_target_rows
            .contains(&(ragnarok.0 as i32)));
    }
}
