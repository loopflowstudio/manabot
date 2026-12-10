//! Exact captured subjects and the private selection facts they retain.
//! Bindings travel with their trigger occurrence, including after its selecting
//! frame finishes. Sampling may change an unknown witness, never its constraints.

use crate::{
    game_object::{ObjectId, PlayerId},
    predicate::CardPredicate,
    zone::ZoneType,
};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct ZoneSelection {
    pub owner: PlayerId,
    pub zone: ZoneType,
    pub predicate: CardPredicate,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct ObjectBinding {
    #[serde(serialize_with = "crate::game_object::exact")]
    pub object: ObjectId,
    /// Membership and predicate at capture, not a predicate re-read after movement.
    pub selection: Option<ZoneSelection>,
    /// Seats that knew this exact witness and its printing at capture. A hand
    /// minimum names no physical copy, and a face-down alias names no printing.
    pub known_to: [bool; 2],
}
