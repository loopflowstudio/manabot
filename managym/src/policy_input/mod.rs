//! Private checkpoint-bound input over immutable v11 observation tables.
//! The rules engine produces the bytes. A policy binds their fields and its own
//! vocabulary once, then reads them without Python or access to a live game.

mod admission;
mod projection;
mod readings;
mod slabs;

pub(crate) use projection::{Options, Projection, ProjectionConfig};

pub(crate) use admission::{Admission, RecordVocabulary};
#[cfg(feature = "python")]
pub(crate) use slabs::FloatSlab;

use crate::agent::observation_layout::{ArrayLayout, Storage};

#[derive(Clone, Copy)]
pub(crate) struct Table<'a> {
    pub capacity: usize,
    pub stride: usize,
    pub offsets: &'a [u8],
    pub values: &'a [u8],
}

impl<'a> Table<'a> {
    pub fn end(&self, group: usize) -> i32 {
        read_i32(self.offsets, group * 4)
    }

    pub fn count(&self, group: usize) -> usize {
        (self.end(group + 1) - self.end(group)) as usize
    }

    pub fn len(&self) -> usize {
        self.values.len() / self.stride
    }

    pub fn group(&self, group: usize) -> std::slice::ChunksExact<'a, u8> {
        let start = self.end(group) as usize * self.stride;
        let end = self.end(group + 1) as usize * self.stride;
        self.values[start..end].chunks_exact(self.stride)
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

    fn number(self, row: &[u8]) -> f32 {
        if self.storage == Storage::Float32 {
            f32::from_bits(read_i32(row, self.offset) as u32)
        } else {
            self.integer(row) as f32
        }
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
