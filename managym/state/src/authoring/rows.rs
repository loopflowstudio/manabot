//! The four top-level rows of a data file and what each must satisfy.

use std::any::Any;

use super::{put, Authoring, AuthoringError, Fields, Json, Keys, Object, Path};
use crate::{
    card::{
        CardDefinition, EmblemDefinition, MeldResultDefinition, PrintedCharacteristics,
        StaticAbility, StaticContinuous, StaticScope, TokenDefinition,
    },
    mana::{Mana, ManaRestriction, SpendPredicate},
    walk::{Visitor, Walk},
};

/// A row of a data file: a definition and the authoring notes beside it.
/// Notes carry rulings and CR citations; they never reach the catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Authored<T> {
    pub notes: Vec<String>,
    pub definition: T,
}

/// A definition a data file holds one per row: its identity keys come first,
/// then the row's notes, then everything else.
pub trait Definition: Sized {
    fn write_identity(&self, out: &mut Object);
    fn write_body(&self, out: &mut Object);
    fn take(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError>;
    /// What a well-formed row must satisfy beyond its shape.
    fn validate(&self) -> Result<(), String>;
}

impl<T: Definition> Authoring for Authored<T> {
    fn to_json(&self) -> Json {
        let mut out = Object::new();
        self.definition.write_identity(&mut out);
        put(&mut out, "notes", &self.notes);
        self.definition.write_body(&mut out);
        Json::Object(out)
    }

    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        let mut fields = Fields::new(value, at)?;
        let definition = T::take(&mut fields, at)?;
        let notes = fields.take("notes", at)?;
        fields.finish(at)?;
        Ok(Self { notes, definition })
    }
}

/// A bare definition reads and writes as a row without notes.
macro_rules! rows {
    ($($ty:ty),+) => {$(
        impl Authoring for $ty {
            fn to_json(&self) -> Json {
                let mut out = Object::new();
                self.write_identity(&mut out);
                self.write_body(&mut out);
                Json::Object(out)
            }

            fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                let mut fields = Fields::new(value, at)?;
                let out = <$ty as Definition>::take(&mut fields, at)?;
                fields.finish(at)?;
                Ok(out)
            }
        }
    )+};
}

rows!(
    CardDefinition,
    TokenDefinition,
    EmblemDefinition,
    MeldResultDefinition
);

const _: () = assert!(
    Keys {
        own: &["key", "scryfall_id", "label", "notes", "back_face"],
        flat: &[],
    }
    .disjoint(&<PrintedCharacteristics as Authoring>::KEYS),
    "a row key shares its name with a characteristic"
);

impl Definition for CardDefinition {
    fn write_identity(&self, out: &mut Object) {
        put(out, "key", &self.key);
        put(out, "scryfall_id", &self.scryfall_id);
    }

    fn write_body(&self, out: &mut Object) {
        self.printed.write_fields(out);
        put(out, "back_face", &self.back_face);
    }

    fn take(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError> {
        Ok(Self {
            key: fields.take("key", at)?,
            scryfall_id: fields.take("scryfall_id", at)?,
            printed: PrintedCharacteristics::take_fields(fields, at)?,
            back_face: fields.take("back_face", at)?,
        })
    }

    fn validate(&self) -> Result<(), String> {
        card_key(self.key)?;
        uuid(self.scryfall_id)?;
        named(&self.printed)?;
        if self.printed.modal_back && self.back_face.is_none() {
            return Err("modal_back needs a back_face".into());
        }
        faces(&self.printed)?;
        match &self.back_face {
            Some(back) => named(back).and_then(|()| faces(back)),
            None => Ok(()),
        }
    }
}

impl Definition for TokenDefinition {
    fn write_identity(&self, out: &mut Object) {
        put(out, "key", &self.key);
        put(out, "scryfall_id", &self.scryfall_id);
    }

    fn write_body(&self, out: &mut Object) {
        self.printed.write_fields(out);
    }

    fn take(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError> {
        Ok(Self {
            key: fields.take("key", at)?,
            scryfall_id: fields.take("scryfall_id", at)?,
            printed: PrintedCharacteristics::take_fields(fields, at)?,
        })
    }

    fn validate(&self) -> Result<(), String> {
        prefixed(self.key, "token.")?;
        self.scryfall_id.map_or(Ok(()), uuid)?;
        named(&self.printed)?;
        faces(&self.printed)
    }
}

impl Definition for EmblemDefinition {
    fn write_identity(&self, out: &mut Object) {
        put(out, "key", &self.key);
        put(out, "label", &self.label);
    }

    fn write_body(&self, out: &mut Object) {
        self.printed.write_fields(out);
    }

    fn take(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError> {
        Ok(Self {
            key: fields.take("key", at)?,
            label: fields.take("label", at)?,
            printed: PrintedCharacteristics::take_fields(fields, at)?,
        })
    }

    fn validate(&self) -> Result<(), String> {
        prefixed(self.key, "emblem.")?;
        if self.label.is_empty() {
            return Err("an emblem needs a label".into());
        }
        faces(&self.printed)
    }
}

impl Definition for MeldResultDefinition {
    fn write_identity(&self, out: &mut Object) {
        put(out, "key", &self.key);
        put(out, "scryfall_id", &self.scryfall_id);
    }

    fn write_body(&self, out: &mut Object) {
        self.printed.write_fields(out);
    }

    fn take(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError> {
        Ok(Self {
            key: fields.take("key", at)?,
            scryfall_id: fields.take("scryfall_id", at)?,
            printed: PrintedCharacteristics::take_fields(fields, at)?,
        })
    }

    fn validate(&self) -> Result<(), String> {
        if !self.key.is_empty() {
            card_key(self.key)?;
        }
        uuid(self.scryfall_id)?;
        named(&self.printed)?;
        faces(&self.printed)
    }
}

fn slug(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn card_key(key: &str) -> Result<(), String> {
    match key.split_once('.') {
        Some((set, card)) if slug(set) && slug(card) => Ok(()),
        _ => Err(format!("key \"{key}\" is not <set>.<card>")),
    }
}

fn prefixed(key: &str, prefix: &str) -> Result<(), String> {
    match key.strip_prefix(prefix) {
        Some(rest) if slug(rest) => Ok(()),
        _ => Err(format!("key \"{key}\" is not {prefix}<name>")),
    }
}

fn uuid(id: &str) -> Result<(), String> {
    let shaped = id.len() == 36
        && id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_digit() || (b'a'..=b'f').contains(&b),
        });
    shaped
        .then_some(())
        .ok_or_else(|| format!("scryfall_id \"{id}\" is not a UUID"))
}

fn named(face: &PrintedCharacteristics) -> Result<(), String> {
    (!face.name.is_empty())
        .then_some(())
        .ok_or_else(|| "a face needs a name".into())
}

/// The rules every face and value inside it must satisfy.
fn faces(face: &PrintedCharacteristics) -> Result<(), String> {
    #[derive(Default)]
    struct Rules(Option<&'static str>);

    impl Visitor for Rules {
        fn node(&mut self, node: &dyn Any) {
            let broken = if let Some(face) = node.downcast_ref::<PrintedCharacteristics>() {
                face.statics
                    .iter()
                    .flat_map(StaticAbility::keyword_triggers)
                    .any(|trigger| face.abilities.contains(&trigger))
                    .then_some("a keyword static adds its own triggers; remove them from abilities")
            } else if let Some(effect) = node.downcast_ref::<StaticContinuous>() {
                (effect.characteristic_defining
                    && (effect.scope != StaticScope::This || effect.condition.is_some()))
                .then_some("a characteristic-defining ability applies to This, without a condition")
            } else if let Some(mana) = node.downcast_ref::<Mana>() {
                mana.classes
                    .as_ref()
                    .is_some_and(|classes| {
                        classes.is_empty()
                            || classes.iter().any(|(_, amounts)| *amounts == [0; 6])
                            || classes.windows(2).any(|pair| pair[0].0 >= pair[1].0)
                    })
                    .then_some("mana classes are sorted, distinct and nonempty")
            } else if let Some(SpendPredicate::Activated { source, .. }) =
                node.downcast_ref::<SpendPredicate>()
            {
                (!source.only_types_and_subtypes())
                    .then_some("activation spending reads only card types and subtypes")
            } else if let Some(ManaRestriction::Only(purposes)) =
                node.downcast_ref::<ManaRestriction>()
            {
                purposes
                    .is_empty()
                    .then_some("a restriction names a purpose")
            } else {
                None
            };
            self.0 = self.0.or(broken);
        }
    }

    let mut rules = Rules::default();
    face.walk(&mut rules);
    rules.0.map_or(Ok(()), |message| Err(message.into()))
}
