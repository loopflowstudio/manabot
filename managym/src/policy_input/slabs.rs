//! Contiguous prepared arrays, addressed by element offset within their dtype.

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
    pub floats: Vec<f32>,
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
    slab!(float, floats, 0, f32);
    slab!(index, indexes, 1, i64);
    slab!(group, groups, 2, i32);
    slab!(mask, masks, 3, u8);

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
