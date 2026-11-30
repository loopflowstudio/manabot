//! Private checkpoint-bound input over immutable v11 observation tables.
//! The rules engine produces the bytes. A policy binds their fields and its own
//! vocabulary once, then reads them without Python or access to a live game.

mod admission;

pub(crate) use admission::{Admission, RecordVocabulary};

use crate::agent::observation_layout::{ArrayLayout, Storage};

#[derive(Clone, Copy)]
pub(crate) struct Table<'a> {
    pub stride: usize,
    pub offsets: &'a [u8],
    pub values: &'a [u8],
}

impl Table<'_> {
    pub fn end(&self, group: usize) -> i32 {
        read_i32(self.offsets, group * 4)
    }

    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        self.values.chunks_exact(self.stride)
    }
}

fn read_i32(bytes: &[u8], at: usize) -> i32 {
    i32::from_ne_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// Position of one physical field in a record whose stride the batch certifies.
#[derive(Clone, Copy)]
struct Field {
    offset: usize,
    storage: Storage,
}

impl Field {
    fn bind(schema: &ArrayLayout, table: &str, name: &str) -> Result<Self, String> {
        let mut offset = 0;
        for field in schema.packed_fields(table) {
            if field.name == name {
                return Ok(Self {
                    offset,
                    storage: field.storage,
                });
            }
            offset += field.storage.bytes();
        }
        Err(format!("missing packed policy input field {table}.{name}"))
    }

    fn integer(self, row: &[u8]) -> i32 {
        match self.storage {
            Storage::Uint8 => i32::from(row[self.offset]),
            Storage::Int32 => read_i32(row, self.offset),
            // The encoder writes a few numeric payloads as floats. A lookup
            // never binds those fields.
            Storage::Float32 => unreachable!("lookup field has float storage"),
        }
    }
}
