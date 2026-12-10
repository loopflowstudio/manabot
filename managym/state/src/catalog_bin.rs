//! The binary form of the card catalog: positional, with LEB128 integers and
//! one byte per enum variant. The build script writes it from the authoring
//! JSON and the same source reads it back in the same build, so it carries no
//! version or fingerprint and is never kept.

use std::{collections::BTreeSet, sync::Arc};

use smallvec::SmallVec;

use crate::{
    card::{CardType, CardTypes, Keyword, Keywords, ManaPaymentAssist, ManaPaymentAssists},
    mana::{ManaCost, SpendPredicates},
    zone::{ZoneSet, ZoneType},
};

pub use managym_state_derive::CatalogBin;

/// The bytes left to decode. Strings borrow from them.
pub struct Reader {
    bytes: &'static [u8],
    at: usize,
    row: usize,
}

impl Reader {
    pub fn new(bytes: &'static [u8]) -> Self {
        Self {
            bytes,
            at: 0,
            row: 0,
        }
    }

    pub fn take(&mut self, count: usize) -> &'static [u8] {
        let end = self.at.checked_add(count);
        let Some(out) = end.and_then(|end| self.bytes.get(self.at..end)) else {
            panic!("card catalog ends inside row {}", self.row)
        };
        self.at += count;
        out
    }

    pub fn byte(&mut self) -> u8 {
        self.take(1)[0]
    }

    pub fn varint(&mut self) -> u64 {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let byte = self.byte();
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return value;
            }
        }
        panic!("card catalog integer overflows in row {}", self.row)
    }

    /// A count followed by that many rows, which must end the bytes.
    pub fn rows<T: CatalogBin>(mut self) -> Vec<T> {
        let count = usize::decode(&mut self);
        let rows = (0..count)
            .map(|row| {
                self.row = row;
                T::decode(&mut self)
            })
            .collect();
        assert!(
            self.at == self.bytes.len(),
            "card catalog has bytes past row {count}"
        );
        rows
    }

    pub fn unknown(&self, ty: &str) -> ! {
        panic!("unknown {ty} variant in card catalog row {}", self.row)
    }
}

pub fn write_varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

pub trait CatalogBin: Sized {
    fn encode(&self, out: &mut Vec<u8>);
    fn decode(input: &mut Reader) -> Self;
}

impl CatalogBin for bool {
    fn encode(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
    fn decode(input: &mut Reader) -> Self {
        input.byte() != 0
    }
}

impl CatalogBin for u8 {
    fn encode(&self, out: &mut Vec<u8>) {
        out.push(*self);
    }
    fn decode(input: &mut Reader) -> Self {
        input.byte()
    }
}

impl CatalogBin for i8 {
    fn encode(&self, out: &mut Vec<u8>) {
        out.push(*self as u8);
    }
    fn decode(input: &mut Reader) -> Self {
        input.byte() as i8
    }
}

macro_rules! unsigned {
    ($($ty:ty),+) => {$(
        impl CatalogBin for $ty {
            fn encode(&self, out: &mut Vec<u8>) {
                write_varint(*self as u64, out);
            }
            fn decode(input: &mut Reader) -> Self {
                input.varint() as $ty
            }
        }
    )+};
}

unsigned!(u16, u32, u64, usize);

macro_rules! signed {
    ($($ty:ty),+) => {$(
        impl CatalogBin for $ty {
            fn encode(&self, out: &mut Vec<u8>) {
                let n = i64::from(*self);
                write_varint(((n << 1) ^ (n >> 63)) as u64, out);
            }
            fn decode(input: &mut Reader) -> Self {
                let n = input.varint();
                ((n >> 1) as i64 ^ -((n & 1) as i64)) as $ty
            }
        }
    )+};
}

signed!(i16, i32, i64);

impl CatalogBin for &'static str {
    fn encode(&self, out: &mut Vec<u8>) {
        self.len().encode(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn decode(input: &mut Reader) -> Self {
        let length = usize::decode(input);
        std::str::from_utf8(input.take(length)).expect("card catalog string is UTF-8")
    }
}

macro_rules! text {
    ($($ty:ty),+) => {$(
        impl CatalogBin for $ty {
            fn encode(&self, out: &mut Vec<u8>) {
                self.len().encode(out);
                out.extend_from_slice(self.as_bytes());
            }
            fn decode(input: &mut Reader) -> Self {
                <&str>::decode(input).into()
            }
        }
    )+};
}

text!(String, Arc<str>, Box<str>);

impl<T: CatalogBin> CatalogBin for Option<T> {
    fn encode(&self, out: &mut Vec<u8>) {
        self.is_some().encode(out);
        if let Some(value) = self {
            value.encode(out);
        }
    }
    fn decode(input: &mut Reader) -> Self {
        bool::decode(input).then(|| T::decode(input))
    }
}

macro_rules! pointers {
    ($($ptr:ident),+) => {$(
        impl<T: CatalogBin> CatalogBin for $ptr<T> {
            fn encode(&self, out: &mut Vec<u8>) {
                (**self).encode(out);
            }
            fn decode(input: &mut Reader) -> Self {
                $ptr::new(T::decode(input))
            }
        }
    )+};
}

pointers!(Box, Arc);

fn sequence<T: CatalogBin>(input: &mut Reader) -> impl Iterator<Item = T> + '_ {
    let count = usize::decode(input);
    (0..count).map(move |_| T::decode(input))
}

macro_rules! collections {
    ($(<$g:ident $(: $bound:path)?> $ty:ty),+) => {$(
        impl<$g: CatalogBin $(+ $bound)?> CatalogBin for $ty {
            fn encode(&self, out: &mut Vec<u8>) {
                self.len().encode(out);
                self.iter().for_each(|item| item.encode(out));
            }
            fn decode(input: &mut Reader) -> Self {
                sequence(input).collect()
            }
        }
    )+};
}

collections!(<T> Vec<T>, <T: Ord> BTreeSet<T>);

impl<A: smallvec::Array> CatalogBin for SmallVec<A>
where
    A::Item: CatalogBin,
{
    fn encode(&self, out: &mut Vec<u8>) {
        self.len().encode(out);
        self.iter().for_each(|item| item.encode(out));
    }
    fn decode(input: &mut Reader) -> Self {
        sequence(input).collect()
    }
}

impl<T: CatalogBin, const N: usize> CatalogBin for [T; N] {
    fn encode(&self, out: &mut Vec<u8>) {
        self.iter().for_each(|item| item.encode(out));
    }
    fn decode(input: &mut Reader) -> Self {
        std::array::from_fn(|_| T::decode(input))
    }
}

impl<A: CatalogBin, B: CatalogBin> CatalogBin for (A, B) {
    fn encode(&self, out: &mut Vec<u8>) {
        self.0.encode(out);
        self.1.encode(out);
    }
    fn decode(input: &mut Reader) -> Self {
        (A::decode(input), B::decode(input))
    }
}

impl CatalogBin for ManaCost {
    fn encode(&self, out: &mut Vec<u8>) {
        assert!(
            self.purpose.is_resolving(),
            "a card definition's cost has no spending purpose"
        );
        self.cost.encode(out);
        self.mana_value.encode(out);
        self.hybrid.encode(out);
        self.monocolored_hybrid.is_some().encode(out);
        if let Some(pips) = &self.monocolored_hybrid {
            pips.encode(out);
        }
        self.x.encode(out);
        self.phyrexian.encode(out);
        self.phyrexian_any.encode(out);
    }

    fn decode(input: &mut Reader) -> Self {
        Self {
            purpose: Default::default(),
            cost: CatalogBin::decode(input),
            mana_value: CatalogBin::decode(input),
            hybrid: CatalogBin::decode(input),
            monocolored_hybrid: CatalogBin::decode(input),
            x: CatalogBin::decode(input),
            phyrexian: CatalogBin::decode(input),
            phyrexian_any: CatalogBin::decode(input),
        }
    }
}

impl CatalogBin for CardTypes {
    fn encode(&self, out: &mut Vec<u8>) {
        let bits = self
            .types
            .iter()
            .fold(0u16, |bits, &ty| bits | 1 << ty as u16);
        bits.encode(out);
    }

    fn decode(input: &mut Reader) -> Self {
        let bits = u16::decode(input);
        CardTypes::new(
            CardType::PERMANENT_TYPES
                .into_iter()
                .chain(CardType::NONCREATURE)
                .filter(|&ty| bits & 1 << ty as u16 != 0),
        )
    }
}

impl CatalogBin for Keywords {
    fn encode(&self, out: &mut Vec<u8>) {
        self.iter().count().encode(out);
        self.iter().for_each(|keyword| out.push(keyword as u8));
    }

    fn decode(input: &mut Reader) -> Self {
        let mut keywords = Keywords::default();
        for _ in 0..usize::decode(input) {
            keywords.insert(Keyword::ALL[usize::from(input.byte())]);
        }
        keywords
    }
}

impl CatalogBin for ZoneSet {
    fn encode(&self, out: &mut Vec<u8>) {
        out.push(self.iter().fold(0, |bits, zone| bits | 1 << zone as u8));
    }

    fn decode(input: &mut Reader) -> Self {
        let bits = input.byte();
        let mut zones = ZoneSet::EMPTY;
        for zone in (0..8).filter(|zone| bits & 1 << zone != 0) {
            zones = zones.union(ZoneSet::single(ZoneType::ALL[zone]));
        }
        zones
    }
}

impl CatalogBin for ManaPaymentAssists {
    fn encode(&self, out: &mut Vec<u8>) {
        out.push(self.iter().fold(0, |bits, assist| bits | assist as u8));
    }

    fn decode(input: &mut Reader) -> Self {
        let bits = input.byte();
        ManaPaymentAssists::new(
            ManaPaymentAssist::ALL
                .into_iter()
                .filter(|&assist| bits & assist as u8 != 0),
        )
    }
}

impl CatalogBin for SpendPredicates {
    fn encode(&self, out: &mut Vec<u8>) {
        self.iter().count().encode(out);
        self.iter().for_each(|predicate| predicate.encode(out));
    }

    fn decode(input: &mut Reader) -> Self {
        SpendPredicates::new(CatalogBin::decode(input))
    }
}
