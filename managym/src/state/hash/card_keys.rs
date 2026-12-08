//! Serialize a receipt with catalog keys wherever its typed records name a definition.
//! The ordinary serializers for observations, recordings, and checkpoints still emit
//! their original numeric representation.

use std::{cell::RefCell, collections::BTreeSet};

use serde::{ser, Serialize, Serializer};

use crate::{cards::content_pack::ContentPack, state::card::CardDefId};

pub(crate) struct CardKeys<'a> {
    content: &'a ContentPack,
    definitions: RefCell<BTreeSet<CardDefId>>,
}

impl<'a> CardKeys<'a> {
    pub(crate) fn new(content: &'a ContentPack) -> Self {
        Self {
            content,
            definitions: RefCell::default(),
        }
    }

    pub(crate) fn encode<'value, T: Serialize + ?Sized + 'value>(
        &'value self,
        value: &'value T,
    ) -> impl Serialize + 'value {
        WithCardKeys { keys: self, value }
    }

    pub(super) fn digest<T: Serialize>(
        &self,
        value: &T,
    ) -> Result<blake3::Hash, serde_json::Error> {
        let bytes = serde_json::to_vec(&self.encode(value))?;
        let mut digest = blake3::Hasher::new();
        digest.update(&bytes);
        digest.update(
            self.content
                .definitions_digest(&self.definitions.borrow())
                .as_bytes(),
        );
        Ok(digest.finalize())
    }
}

struct WithCardKeys<'a, T> {
    keys: &'a CardKeys<'a>,
    value: T,
}

impl<T: Serialize> Serialize for WithCardKeys<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.value.serialize(WithCardKeys {
            keys: self.keys,
            value: serializer,
        })
    }
}

macro_rules! forward_scalars {
    ($($method:ident($($arg:ident: $ty:ty),*)),+ $(,)?) => {
        $(
            fn $method(self, $($arg: $ty),*) -> Result<Self::Ok, Self::Error> {
                self.value.$method($($arg),*)
            }
        )+
    };
}

macro_rules! forward_compounds {
    ($($kind:ident, $method:ident($($arg:ident: $ty:ty),*);)+) => {
        $(
            type $kind = WithCardKeys<'a, S::$kind>;

            fn $method(self, $($arg: $ty),*) -> Result<Self::$kind, Self::Error> {
                Ok(WithCardKeys {
                    keys: self.keys,
                    value: self.value.$method($($arg),*)?,
                })
            }
        )+
    };
}

impl<'a, S: Serializer> Serializer for WithCardKeys<'a, S> {
    type Ok = S::Ok;
    type Error = S::Error;

    forward_scalars! {
        serialize_bool(value: bool), serialize_char(value: char),
        serialize_i8(value: i8), serialize_i16(value: i16), serialize_i32(value: i32),
        serialize_i64(value: i64), serialize_i128(value: i128),
        serialize_u8(value: u8), serialize_u16(value: u16), serialize_u32(value: u32),
        serialize_u64(value: u64), serialize_u128(value: u128),
        serialize_f32(value: f32), serialize_f64(value: f64),
        serialize_str(value: &str), serialize_bytes(value: &[u8]),
        serialize_none(), serialize_unit(), serialize_unit_struct(name: &'static str),
        serialize_unit_variant(name: &'static str, index: u32, variant: &'static str),
    }

    forward_compounds! {
        SerializeSeq, serialize_seq(len: Option<usize>);
        SerializeTuple, serialize_tuple(len: usize);
        SerializeTupleStruct, serialize_tuple_struct(name: &'static str, len: usize);
        SerializeTupleVariant, serialize_tuple_variant(name: &'static str, index: u32, variant: &'static str, len: usize);
        SerializeMap, serialize_map(len: Option<usize>);
        SerializeStruct, serialize_struct(name: &'static str, len: usize);
        SerializeStructVariant, serialize_struct_variant(name: &'static str, index: u32, variant: &'static str, len: usize);
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        self.value.serialize_some(&self.keys.encode(value))
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        if name != "CardDefId" {
            return self
                .value
                .serialize_newtype_struct(name, &self.keys.encode(value));
        }
        let id = serde_json::to_value(value)
            .and_then(serde_json::from_value::<u32>)
            .map(CardDefId)
            .map_err(ser::Error::custom)?;
        if id == CardDefId::ANONYMOUS {
            return self.value.serialize_str("<anonymous>");
        }

        let key = self
            .keys
            .content
            .stable_key(id)
            .ok_or_else(|| ser::Error::custom(format!("unknown card definition {}", id.0)))?;
        self.keys.definitions.borrow_mut().insert(id);
        self.value.serialize_str(key)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.value
            .serialize_newtype_variant(name, index, variant, &self.keys.encode(value))
    }

    fn is_human_readable(&self) -> bool {
        self.value.is_human_readable()
    }
}

macro_rules! forward_fields {
    ($($kind:ident { $($method:ident($($arg:ident: $ty:ty)?)),+ });+ $(;)?) => {
        $(
            impl<S: ser::$kind> ser::$kind for WithCardKeys<'_, S> {
                type Ok = S::Ok;
                type Error = S::Error;

                $(
                    fn $method<T: Serialize + ?Sized>(
                        &mut self,
                        $($arg: $ty,)?
                        value: &T,
                    ) -> Result<(), Self::Error> {
                        self.value.$method($($arg,)? &self.keys.encode(value))
                    }
                )+

                fn end(self) -> Result<Self::Ok, Self::Error> {
                    self.value.end()
                }
            }
        )+
    };
}

forward_fields! {
    SerializeSeq { serialize_element() };
    SerializeTuple { serialize_element() };
    SerializeTupleStruct { serialize_field() };
    SerializeTupleVariant { serialize_field() };
    SerializeMap { serialize_key(), serialize_value() };
    SerializeStruct { serialize_field(key: &'static str) };
    SerializeStructVariant { serialize_field(key: &'static str) };
}
