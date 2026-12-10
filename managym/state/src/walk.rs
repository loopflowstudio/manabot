//! Typed, exhaustive traversal of card-definition AST types.
//!
//! `#[derive(Walk)]` visits every field and variant, so a reader written as a
//! [`Visitor`] sees new fields and variants without edits. A type with a
//! custom `Serialize` hand-writes `Walk` to visit what it serializes.

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    rc::Rc,
    sync::Arc,
};

pub use managym_state_derive::Walk;
use smallvec::SmallVec;

/// Receives each node of a walk in pre-order. Implementors downcast `node`
/// or `value` to the types they read and ignore the rest.
pub trait Visitor {
    /// Every `Walk` value, before its children.
    fn node(&mut self, _node: &dyn Any) {}
    /// A named field of `owner` (`Type` or `Type::Variant`) and its value,
    /// under the name serde gives it.
    fn field(&mut self, _owner: &'static str, _field: &'static str, _value: &dyn Any) {}
    /// An enum variant of `ty` about to have its payload walked.
    fn variant(&mut self, _ty: &'static str, _name: &'static str) {}
}

pub trait Walk {
    fn walk(&self, v: &mut dyn Visitor);
}

macro_rules! walk_leaf {
    ($($ty:ty),+ $(,)?) => {
        $(impl Walk for $ty {
            fn walk(&self, v: &mut dyn Visitor) {
                v.node(self);
            }
        })+
    };
}

walk_leaf!(
    bool,
    u8,
    u16,
    u32,
    u64,
    usize,
    i8,
    i16,
    i32,
    i64,
    isize,
    f32,
    f64,
    char,
    String,
    (),
    std::num::NonZeroU8,
    std::num::NonZeroU16,
    std::num::NonZeroU32,
    std::num::NonZeroU64,
    std::num::NonZeroUsize,
);

impl<T: Walk + ?Sized> Walk for &T {
    fn walk(&self, v: &mut dyn Visitor) {
        (**self).walk(v)
    }
}

macro_rules! walk_pointer {
    ($($ptr:ident),+) => {
        $(impl<T: Walk + ?Sized> Walk for $ptr<T> {
            fn walk(&self, v: &mut dyn Visitor) {
                (**self).walk(v)
            }
        })+
    };
}

walk_pointer!(Box, Arc, Rc);

impl<T: Walk> Walk for Option<T> {
    fn walk(&self, v: &mut dyn Visitor) {
        if let Some(value) = self {
            value.walk(v);
        }
    }
}

impl<T: Walk> Walk for [T] {
    fn walk(&self, v: &mut dyn Visitor) {
        self.iter().for_each(|item| item.walk(v));
    }
}

impl<T: Walk, const N: usize> Walk for [T; N] {
    fn walk(&self, v: &mut dyn Visitor) {
        self.iter().for_each(|item| item.walk(v));
    }
}

impl<T: Walk> Walk for Vec<T> {
    fn walk(&self, v: &mut dyn Visitor) {
        self.iter().for_each(|item| item.walk(v));
    }
}

impl<T: Walk, A: smallvec::Array<Item = T>> Walk for SmallVec<A> {
    fn walk(&self, v: &mut dyn Visitor) {
        self.iter().for_each(|item| item.walk(v));
    }
}

impl<T: Walk> Walk for BTreeSet<T> {
    fn walk(&self, v: &mut dyn Visitor) {
        self.iter().for_each(|item| item.walk(v));
    }
}

impl<T: Walk, S> Walk for HashSet<T, S> {
    fn walk(&self, v: &mut dyn Visitor) {
        self.iter().for_each(|item| item.walk(v));
    }
}

impl<K: Walk, V: Walk> Walk for BTreeMap<K, V> {
    fn walk(&self, v: &mut dyn Visitor) {
        for (key, value) in self {
            key.walk(v);
            value.walk(v);
        }
    }
}

impl<K: Walk, V: Walk, S> Walk for HashMap<K, V, S> {
    fn walk(&self, v: &mut dyn Visitor) {
        for (key, value) in self {
            key.walk(v);
            value.walk(v);
        }
    }
}

macro_rules! walk_tuple {
    ($(($($name:ident),+))+) => {
        $(impl<$($name: Walk),+> Walk for ($($name,)+) {
            #[allow(non_snake_case)]
            fn walk(&self, v: &mut dyn Visitor) {
                let ($($name,)+) = self;
                $($name.walk(v);)+
            }
        })+
    };
}

walk_tuple!((A)(A, B)(A, B, C)(A, B, C, D));

impl Walk for str {
    fn walk(&self, _: &mut dyn Visitor) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Serialize, Walk)]
    #[serde(rename = "Wire")]
    enum Renamed {
        Value(u32),
    }

    #[test]
    fn walk_reports_the_serialized_type_name() {
        #[derive(Default)]
        struct Seen(Vec<(&'static str, &'static str)>);
        impl Visitor for Seen {
            fn variant(&mut self, ty: &'static str, name: &'static str) {
                self.0.push((ty, name));
            }
        }
        let mut seen = Seen::default();
        Renamed::Value(1).walk(&mut seen);
        assert_eq!(seen.0, [("Wire", "Value")]);
    }
}
