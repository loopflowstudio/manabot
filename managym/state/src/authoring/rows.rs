//! The four top-level rows of a data file and what each must satisfy.

use std::any::Any;

use super::{Authoring, AuthoringError, Fields, Json, Object, Path};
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

/// A definition a data file holds one per row.
pub trait Definition: Authoring {
    /// What a well-formed row must satisfy beyond its shape.
    fn validate(&self) -> Result<(), String>;
}

/// Notes sit between a row's identity keys and its characteristics.
impl<T: Definition> Authoring for Authored<T> {
    fn to_json(&self) -> Json {
        let mut out = Object::new();
        self.definition.write_fields(&mut out);
        if !self.notes.is_empty() {
            let name = out.iter().position(|(key, _)| key == "name");
            let at = name.unwrap_or(out.len());
            out.insert(at, ("notes".to_string(), self.notes.to_json()));
        }
        Json::Object(out)
    }

    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
        let mut fields = Fields::new(value, at)?;
        let notes = fields.take("notes", at)?;
        let definition = T::take_fields(&mut fields, at)?;
        fields.finish(at)?;
        Ok(Self { notes, definition })
    }
}

const _: () = assert!(
    !<PrintedCharacteristics as Authoring>::KEYS.contains("notes"),
    "a characteristic shares its name with the row notes"
);

impl Definition for CardDefinition {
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
    fn validate(&self) -> Result<(), String> {
        prefixed(self.key, "token.")?;
        self.scryfall_id.map_or(Ok(()), uuid)?;
        named(&self.printed)?;
        faces(&self.printed)
    }
}

impl Definition for EmblemDefinition {
    fn validate(&self) -> Result<(), String> {
        prefixed(self.key, "emblem.")?;
        if self.label.is_empty() {
            return Err("an emblem needs a label".into());
        }
        faces(&self.printed)
    }
}

impl Definition for MeldResultDefinition {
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
                (!source.only_types_subtypes_and_colors())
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
