//! Contiguous prepared arrays, addressed by element offset within their dtype.

use std::ops::{Deref, DerefMut};
use std::slice;

const FLOATS_PER_BLOCK: usize = 16;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct FloatBlock([f32; FLOATS_PER_BLOCK]);

const _: () = assert!(size_of::<FloatBlock>() == size_of::<[f32; FLOATS_PER_BLOCK]>());

/// Each array occupies whole blocks so both its base and its offset are aligned.
#[derive(Default)]
pub(crate) struct FloatSlab(Vec<FloatBlock>);

impl FloatSlab {
    pub fn for_arrays(arrays: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let blocks = arrays
            .into_iter()
            .map(|(count, len)| count * len.div_ceil(FLOATS_PER_BLOCK))
            .sum();
        Self(Vec::with_capacity(blocks))
    }

    fn append(&mut self, len: usize, fill: f32) -> usize {
        let blocks = self.0.len();
        let end = blocks + len.div_ceil(FLOATS_PER_BLOCK);
        #[cfg(test)]
        assert!(end <= self.0.capacity(), "float slab reservation exhausted");
        self.0.resize(end, FloatBlock([fill; FLOATS_PER_BLOCK]));
        blocks * FLOATS_PER_BLOCK
    }

    fn element_count(&self) -> usize {
        self.0.len() * FLOATS_PER_BLOCK
    }

    #[cfg(feature = "python")]
    pub fn raw_parts(&mut self) -> (*mut f32, usize) {
        (self.0.as_mut_ptr().cast(), self.element_count())
    }
}

impl Deref for FloatSlab {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        // Each initialized block is exactly sixteen consecutive floats.
        unsafe { slice::from_raw_parts(self.0.as_ptr().cast(), self.element_count()) }
    }
}

impl DerefMut for FloatSlab {
    fn deref_mut(&mut self) -> &mut [f32] {
        let len = self.element_count();
        // The exclusive slab borrow covers all initialized floats in its blocks.
        unsafe { slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), len) }
    }
}

pub(crate) struct Array {
    pub name: String,
    pub dtype: usize,
    pub start: usize,
    pub shape: Vec<usize>,
}

pub(crate) struct CompactAttention {
    pub batches: Vec<i64>,
    pub slots: Vec<i64>,
    pub key_mask: Vec<f32>,
    pub width: usize,
}

#[derive(Default)]
pub(crate) struct Prepared {
    pub arrays: Vec<Array>,
    pub floats: FloatSlab,
    pub indexes: Vec<i64>,
    pub groups: Vec<i32>,
    pub masks: Vec<u8>,
    pub fact_lengths: Vec<usize>,
    pub effect_lengths: Vec<usize>,
    pub definitions: Option<Vec<i64>>,
    pub compact_attention: Option<CompactAttention>,
    pub legal_support: bool,
}

// Keep rows of each dtype together through the Python buffer and device copy.
macro_rules! slab {
    ($method:ident, $field:ident, $dtype:expr, $ty:ty) => {
        pub fn $method(&mut self, name: impl Into<String>, shape: &[usize], fill: $ty) -> usize {
            let start = self.$field.len();
            self.$field
                .resize(start + shape.iter().product::<usize>(), fill);
            self.arrays.push(Array {
                name: name.into(),
                dtype: $dtype,
                start,
                shape: shape.to_vec(),
            });
            start
        }
    };
}

impl Prepared {
    slab!(index, indexes, 1, i64);
    slab!(group, groups, 2, i32);
    slab!(mask, masks, 3, u8);

    pub fn float(&mut self, name: impl Into<String>, shape: &[usize], fill: f32) -> usize {
        let start = self.floats.append(shape.iter().product(), fill);
        self.arrays.push(Array {
            name: name.into(),
            dtype: 0,
            start,
            shape: shape.to_vec(),
        });
        start
    }

    pub fn schedule(&mut self, name: &str, tokens: usize, sequences: usize) {
        self.index(format!("{name}/gather"), &[tokens], 0);
        self.index(format!("{name}/unpack"), &[tokens], 0);
        self.index(format!("{name}/restore"), &[sequences], 0);
    }

    pub fn put_indexes(&mut self, name: impl Into<String>, values: &[i64]) {
        let start = self.index(name, &[values.len()], 0);
        self.indexes[start..][..values.len()].copy_from_slice(values);
    }
}
