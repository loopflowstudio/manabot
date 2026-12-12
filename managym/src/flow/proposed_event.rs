//! Typed proposed-event, replacement/prevention, and commit pipeline.
//!
//! `GameEvent` remains the factual committed-event stream consumed by
//! triggers, observations, and presentation. A batch retains proposals until
//! every replacement has been chosen, then commits them under one pre-event
//! source snapshot and returns its results with the consequences its caller
//! runs next.

use super::history_reads::PlayerHistoryFact;
use crate::state::ability::{InlineTrigger, TriggerCarrier};
use std::{cell::LazyCell, collections::VecDeque, sync::Arc};

use super::{
    decision::{Decision, EffectFrame},
    identity::{DepartedObject, LatestAppearance, Transition},
    layers::{EnteringPermanent, EntryMoment},
    statics::{Asker, BoardFeature, Characteristics},
};
use crate::state::{
    ability::{DamageKind, DayNight, EffectValue, LibraryEnd, ObjectClause, TurnStep},
    card::{
        CardType, DamageRecipient, DamageSource, DamageTransform, EntryCopyScope, EntryScope,
        EntryUnless, GraveyardMover, ReplacementZone, Skipped, SpellProfile, TokenReplacement,
    },
};
use crate::{
    agent::ability_description::{condition_text, counter_description, describe_value},
    cards::content_pack::default_content_pack,
    flow::{event::GameEvent, game::Game},
    state::{
        card::{CardDefId, Keyword, ReplacementEffect, StaticAbility},
        effect::{Affected, ContinuousEffect, Modification},
        game_object::{
            AbilitySource, CardId, ObjectId, ObjectKind, PermanentId, PermanentLki, PlayerId,
            Target, Timestamp,
        },
        payment::How,
        permanent::{CounterKind, Counters, SpellEntry},
        predicate::{CardPredicate, PredicateSource},
        zone::ZoneType,
    },
};

/// The instruction that made a hand departure a discard, retained when its
/// destination changes. A resolving cost is caused by the resolving ability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum DiscardCause {
    Effect {
        controller: PlayerId,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        source: Option<ObjectId>,
    },
    Cost(PlayerId),
    Cleanup,
}

impl DiscardCause {
    pub(crate) fn cause_and_player(self) -> (EventCause, Option<PlayerId>) {
        match self {
            Self::Effect { controller, .. } => (EventCause::Effect, Some(controller)),
            Self::Cost(player) => (EventCause::Cost, Some(player)),
            Self::Cleanup => (EventCause::TurnAction, None),
        }
    }

    pub(crate) fn effect(frame: &super::decision::EffectFrame) -> Self {
        Self::Effect {
            controller: frame.resolving_controller.unwrap_or(frame.controller),
            source: frame.source_ref(),
        }
    }
}

/// Where a rebound spell's move stands (CR 702.88a).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Rebound {
    /// Cast from its owner's hand, resolving: its own replacement exiles it.
    Resolving,
    /// Exiled by that replacement: its owner's next upkeep trigger casts it.
    Exiled,
}

/// How a card enters its new zone.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ZoneEntry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chosen: Option<Arc<crate::state::permanent::ValueChoice>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub discard: Option<DiscardCause>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cast_from: Option<ZoneType>,
    /// The resolving Adventure proposes a graveyard move. Only its own
    /// replacement transfers the right to cast to the exile successor.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolving_adventure: Option<PlayerId>,
    /// The graveyard move that finishes a resolving instant or sorcery
    /// (CR 608.2n).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub resolved_spell: bool,
    /// Rebound (CR 702.88a) progress of the spell's own move.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rebound: Option<Rebound>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adventure_player: Option<PlayerId>,
    #[serde(
        rename = "cast_adventure",
        skip_serializing_if = "SpellProfile::is_front"
    )]
    pub profile: SpellProfile,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub prepared: bool,
    /// Shuffle the owner's library after the batch, revealing this card first
    /// when requested. A replaced mill can shuffle without a zone change.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shuffle_library: Option<bool>,
    /// An exact library position survives a simultaneous shuffle (CR 701.24g).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library_end: Option<LibraryEnd>,
    /// Battlefield: enters tapped.
    pub tapped: bool,
    /// Battlefield: continuous effects already applying as it enters
    /// (CR 611.2e). Boxed so ordinary moves stay small and allocate nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_modifications: Option<Arc<EntryModifications>>,
    /// Battlefield: enters attacking this defender (CR 508.4).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attack_target: Option<super::combat::AttackTarget>,
    /// Battlefield: a replacement has it enter attacking; its controller still
    /// chooses the defender (CR 508.4, 614.1c).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub enters_attacking: bool,
    /// Battlefield: enters blocking this exact attacker (CR 400.7, 509.3d).
    #[serde(
        serialize_with = "crate::state::game_object::exact",
        skip_serializing_if = "Option::is_none"
    )]
    pub blocked_attacker: Option<ObjectId>,
    /// Battlefield or exile: enters with these counters ("exile it with a
    /// stash counter on it").
    pub counters: Counters,
    /// A resolving permanent spell supplies its choices and payment. The
    /// stack and suspended frame already serialize these, except the entry's
    /// historical X projection.
    #[serde(rename = "x", serialize_with = "entry_x")]
    pub spell: Option<Arc<SpellEntry>>,
    /// Battlefield: enters under this player's control; `None` is its owner.
    /// A resolving permanent spell enters under its controller (CR 110.2).
    pub controller: Option<PlayerId>,
    /// Exile: enters face down (foretell, CR 702.143a), so the move is
    /// secret from everyone but its owner (CR 406.3).
    pub face_down: bool,
    /// Battlefield: what the entering permanent shows.
    #[serde(flatten)]
    pub face: EntryFace,
    /// CR 614.1c, 614.12: this entry owns the prospective copy already on
    /// the row. It is an instruction for the new object, not old copy state
    /// carried across a zone change. The row already records its values.
    #[serde(skip)]
    pub entry_copy: bool,
    /// Battlefield: an Aura spell enters attached to this object (CR 303.4f),
    /// so triggers on its entry see it attached (CR 603.6a).
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "crate::state::game_object::exact"
    )]
    pub attached_to: Option<crate::state::game_object::AttachmentTarget>,
    /// How a card leaving a library relates to remembered library order.
    #[serde(flatten)]
    pub library_departure: LibraryDeparture,
}

/// Which remembered library positions a departure from a library consumes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LibraryDeparture {
    /// Unknown provenance: remembered order is forgotten.
    #[default]
    Unspecified,
    /// Sequential removal from the top prefix (draw, mill, top exile, top
    /// cast or play).
    Top,
    /// A private choice from a looked-at prefix (surveil, manifest dread,
    /// pile split, selected move, state edit).
    Inspected,
}

impl LibraryDeparture {
    /// The departure of the top card when `is_top`, else unspecified.
    pub(crate) fn top_if(is_top: bool) -> Self {
        if is_top {
            Self::Top
        } else {
            Self::Unspecified
        }
    }
}

/// Recorded bytes keep the historical optional boolean keys.
impl serde::Serialize for LibraryDeparture {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Keys {
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            library_top_departure: bool,
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            inspected_library_departure: bool,
        }
        Keys {
            library_top_departure: *self == Self::Top,
            inspected_library_departure: *self == Self::Inspected,
        }
        .serialize(serializer)
    }
}

impl ZoneEntry {
    /// An entry for a sequential departure from the top of a library.
    pub(crate) fn library_top() -> Self {
        Self {
            library_departure: LibraryDeparture::Top,
            ..Self::default()
        }
    }
}

/// Continuous effects already applying when an object enters (CR 611.2e),
/// resolved as the instruction moving it resolves. They become indefinite
/// records with the entrant's timestamp.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct EntryModifications {
    pub modifications: Vec<Modification>,
    pub source: Option<CardDefId>,
    pub controller: PlayerId,
}

impl EntryModifications {
    /// Whether an entrant whose own types include Land (`printed_land`) is a
    /// land after these type-changing effects (CR 305.1, "a land enters").
    pub fn is_land(&self, printed_land: bool) -> bool {
        self.modifications
            .iter()
            .fold(printed_land, |land, modification| match modification {
                Modification::AddTypes(types) => land || types.contains(&CardType::Land),
                Modification::SetTypes { types, .. } => types.contains(&CardType::Land),
                _ => land,
            })
    }
}

/// What a card shows as it enters the battlefield. The forms exclude one
/// another: a manifest shows no face, and a meld result is the combined
/// card's single face.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum EntryFace {
    #[default]
    Front,
    /// A transforming double-faced card enters transformed (CR 712.11a).
    Transformed,
    /// A modal double-faced card played or cast as its back face enters
    /// with that face up (CR 712.9, 712.10). It never transforms.
    ModalBack,
    /// A face-down nameless 2/2 creature (CR 708.2a): a manifest
    /// (CR 701.40a) or a resolving face-down spell (CR 702.37c).
    FaceDown,
    /// This card and `partner` enter melded as the `result` card
    /// (CR 701.42a, 713.6).
    Melded { partner: CardId, result: CardDefId },
}

impl EntryFace {
    /// The face a permanent spell or land shows when it resolves or is played
    /// as `profile`. A back face is a modal card's back face, or the
    /// transformed face of a card cast with disturb (CR 702.146b, 712.10).
    pub(crate) fn played_as(
        profile: SpellProfile,
        card: &crate::state::game_object::Object,
    ) -> Self {
        match profile {
            SpellProfile::BackFace if card.retained_base().1.modal_back => Self::ModalBack,
            SpellProfile::BackFace => Self::Transformed,
            SpellProfile::FaceDown => Self::FaceDown,
            _ => Self::Front,
        }
    }
}

/// Recorded bytes keep the historical entry keys in their order: `manifested`
/// only when true, `transformed` always, `modal_back` only when true and
/// `meld` as a `[partner, result]` pair only when present.
impl serde::Serialize for EntryFace {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Keys {
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            manifested: bool,
            transformed: bool,
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            modal_back: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            meld: Option<(CardId, CardDefId)>,
        }
        Keys {
            manifested: *self == EntryFace::FaceDown,
            transformed: *self == EntryFace::Transformed,
            modal_back: *self == EntryFace::ModalBack,
            meld: match *self {
                EntryFace::Melded { partner, result } => Some((partner, result)),
                _ => None,
            },
        }
        .serialize(serializer)
    }
}

fn entry_x<S: serde::Serializer>(
    spell: &Option<Arc<SpellEntry>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_u8(spell.as_ref().map_or(0, |entry| entry.x))
}

impl ZoneEntry {
    fn replacement_frame(&self, controller: PlayerId, source: ObjectId) -> EffectFrame {
        EffectFrame {
            source_identity: Some(AbilitySource::exact(source)),
            kicked: self.spell.as_ref().is_some_and(|spell| spell.kicked),
            x: self.spell.as_ref().map_or(0, |spell| i32::from(spell.x)),
            spent: self
                .spell
                .as_ref()
                .and_then(|spell| spell.payment.clone())
                .unwrap_or_default(),
            ..EffectFrame::new(controller, Vec::new())
        }
    }

    pub(super) fn manifested(controller: PlayerId) -> Self {
        Self {
            face: EntryFace::FaceDown,
            controller: Some(controller),
            ..Default::default()
        }
    }

    /// The entering object shows no printing: a foretold exile or a
    /// face-down permanent (CR 406.3, 708.2).
    pub(crate) fn is_face_down(&self) -> bool {
        self.face_down || self.face == EntryFace::FaceDown || self.profile == SpellProfile::FaceDown
    }

    /// Apply entry counters granted by the mana spent to cast this spell and
    /// any stack-bound entry counter grants.
    pub(crate) fn from_spell(
        controller: PlayerId,
        spell: SpellEntry,
        extra_entry_counters: Option<&Counters>,
    ) -> Self {
        let mut counters = Counters::default();
        if let Some(receipt) = &spell.payment {
            counters.change(
                CounterKind::PlusOnePlusOne,
                i32::from(receipt.entry_counters()),
            );
        }
        if let Some(extra) = extra_entry_counters {
            for (kind, count) in extra.iter() {
                counters.change(kind, count);
            }
        }
        Self {
            controller: Some(controller),
            spell: Some(Arc::new(spell)),
            counters,
            ..Self::default()
        }
    }

    /// The terms `zone` takes: battlefield terms only for the battlefield;
    /// face down and counters for exile.
    pub(crate) fn for_zone(&self, zone: ZoneType) -> Self {
        let mut entry = match zone {
            ZoneType::Battlefield => Self {
                face_down: false,
                ..self.clone()
            },
            ZoneType::Stack => Self {
                profile: self.profile,
                ..Default::default()
            },
            ZoneType::Graveyard => Self {
                resolving_adventure: self.resolving_adventure,
                resolved_spell: self.resolved_spell,
                rebound: self.rebound,
                ..Default::default()
            },
            ZoneType::Exile => Self {
                adventure_player: self.adventure_player,
                rebound: self.rebound,
                face_down: self.face_down,
                counters: self.counters.clone(),
                ..Self::default()
            },
            _ => Self::default(),
        };
        entry.shuffle_library = self.shuffle_library;
        if zone == ZoneType::Library {
            entry.library_end = self.library_end;
        }
        entry.discard = self.discard;
        entry.library_departure = self.library_departure;
        entry
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum ProposedDamageTarget {
    Player(PlayerId),
    Object(#[serde(serialize_with = "crate::state::game_object::exact")] ObjectId),
}

/// Initial cause is retained even after a replacement makes the placement an
/// effect for CR 614.16. Payment/turn completion still belongs to its caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum EventCause {
    Effect,
    Cost,
    TurnAction,
    /// A state-based action, which is not an effect (CR 704.1).
    StateBasedAction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct CounterProvenance {
    pub cause: EventCause,
    pub replaced: bool,
    /// A resolving training ability puts these counters on its source
    /// (CR 702.149c): committing one makes that creature train.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub training: bool,
}

impl CounterProvenance {
    pub(crate) const fn new(cause: EventCause) -> Self {
        Self {
            cause,
            replaced: false,
            training: false,
        }
    }

    fn is_effect(self) -> bool {
        self.cause == EventCause::Effect || self.replaced
    }
}

/// Copiable values are captured before a creation can suspend. No physical
/// token or identity exists until creation replacements have finished.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum TokenSource {
    /// The token definition with this `token.*` key, with the base power and
    /// toughness a creating effect defines in place of the definition's.
    Registered {
        key: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        base_pt: Option<(i32, i32)>,
    },
    Copy {
        #[serde(flatten)]
        values: crate::state::game_object::CopiableValues,
        exceptions: Vec<crate::state::effect::CopyException>,
    },
}

impl TokenSource {
    fn matches(&self, predicate: &CardPredicate, source: Option<PredicateSource<'_>>) -> bool {
        let pack = default_content_pack();
        match self {
            Self::Registered { key, .. } => pack
                .token_id(key)
                .and_then(|id| pack.definition(id))
                .is_some_and(|row| {
                    predicate.matches_printed_spell(
                        &row.printed,
                        ObjectKind::Token,
                        source.as_ref(),
                        0,
                    )
                }),
            Self::Copy { values, exceptions } => {
                let mut face = std::borrow::Cow::Borrowed(&*values.definition.printed);
                for exception in exceptions {
                    exception.apply(face.to_mut());
                }
                predicate.matches_printed_spell(&face, ObjectKind::Token, source.as_ref(), 0)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProposedEvent {
    Damage {
        source: Option<ObjectId>,
        target: ProposedDamageTarget,
        amount: i32,
        combat: bool,
    },
    LifeChange {
        /// The damage source whose lifelink generated this batch member. V16
        /// already records its contributing damage in the same batch.
        lifelink: Option<ObjectId>,
        player: PlayerId,
        delta: i32,
    },
    PlayerCounterChange {
        player: PlayerId,
        kind: CounterKind,
        delta: i32,
        /// Who put the counters; a positive change announces
        /// `PlayerCountersPut` for them (CR 122.6).
        by: Option<PlayerId>,
    },
    Destroy {
        target: ObjectId,
        cause: EventCause,
        /// CR 701.19c: regeneration shields don't apply to it.
        cant_regenerate: bool,
    },
    Sacrifice {
        target: ObjectId,
    },
    CreateTokens {
        definition: Box<TokenSource>,
        controller: PlayerId,
        count: i32,
        /// Further tokens added to this creation by replacements (CR 614.1a,
        /// "plus a Frog"); they share its entry terms and batch. Boxed and
        /// absent until a replacement adds one, so every proposal stays small.
        added: Option<Box<Vec<(TokenSource, i32)>>>,
        entry: ZoneEntry,
    },
    CounterChange {
        provenance: CounterProvenance,
        target: ObjectId,
        kind: CounterKind,
        delta: i32,
        by: Option<PlayerId>,
    },
    ZoneMove {
        object_id: ObjectId,
        from: Option<ZoneType>,
        to: ZoneType,
        entry: ZoneEntry,
    },
    /// One card drawn (CR 121.2): drawing several cards is that many events.
    /// `draw_step` marks the active player's turn-based draw (CR 504.1).
    Draw {
        player: PlayerId,
        draw_step: bool,
    },
    /// A creature connives (CR 701.50a), proposed so a "would connive"
    /// replacement can apply (CR 614.1a). It changes nothing itself: its
    /// binding runs the draw, discard and counter when nothing replaced it.
    /// `controller` is the creature's controller, or its last known one.
    Connive {
        conniver: ObjectId,
        controller: PlayerId,
    },
    /// `player` mills `count` cards (CR 701.17a), proposed so a "would mill"
    /// replacement can apply (CR 614.1a). It never commits: once every mill
    /// in the batch has finished its replacements it expands into
    /// library-to-graveyard moves (CR 616.1g), so no library card is
    /// identified while a mill replacement choice is pending.
    Mill {
        player: PlayerId,
        count: i32,
    },
}

impl ProposedEvent {
    /// An effect's instruction to destroy `target` (CR 701.8b).
    pub(crate) fn destroy(target: ObjectId) -> Self {
        Self::Destroy {
            target,
            cause: EventCause::Effect,
            cant_regenerate: false,
        }
    }

    pub(super) fn put_counters(
        recipient: Affected,
        kind: CounterKind,
        count: i32,
        by: PlayerId,
    ) -> Option<Self> {
        // CR 107.1b: a negative placement cannot become a removal.
        if count <= 0 {
            return None;
        }
        let by = Some(by);
        match recipient {
            Affected::Player(player) => Some(Self::PlayerCounterChange {
                player,
                kind,
                delta: count,
                by,
            }),
            Affected::Object(target) => Some(Self::CounterChange {
                target,
                provenance: CounterProvenance::new(EventCause::Effect),
                kind,
                delta: count,
                by,
            }),
            Affected::NextSpell(_) => None,
        }
    }
}

// V16 records the former bare row and optional exact identity. Project both
// from the proposal's one identity and source zone; they cannot disagree.
impl serde::Serialize for ProposedEvent {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStructVariant;
        match self {
            Self::Damage {
                source,
                target,
                amount,
                combat,
            } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 0, "Damage", 4)?;
                variant.serialize_field("source", &RecordedExact(source))?;
                variant.serialize_field("target", target)?;
                variant.serialize_field("amount", amount)?;
                variant.serialize_field("combat", combat)?;
                variant.end()
            }
            Self::PlayerCounterChange {
                player,
                kind,
                delta,
                ..
            } => {
                let mut variant = serializer.serialize_struct_variant(
                    "ProposedEvent",
                    7,
                    "PlayerCounterChange",
                    3,
                )?;
                variant.serialize_field("player", player)?;
                variant.serialize_field("kind", kind)?;
                variant.serialize_field("delta", delta)?;
                variant.end()
            }
            Self::LifeChange { player, delta, .. } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 1, "LifeChange", 2)?;
                variant.serialize_field("player", player)?;
                variant.serialize_field("delta", delta)?;
                variant.end()
            }
            Self::Destroy {
                target,
                cause,
                cant_regenerate,
            } => {
                // Recorded effect destructions carry no cause.
                let caused = *cause != EventCause::Effect;
                let mut variant = serializer.serialize_struct_variant(
                    "ProposedEvent",
                    2,
                    "Destroy",
                    1 + usize::from(caused) + usize::from(*cant_regenerate),
                )?;
                variant.serialize_field("target", &RecordedExact(target))?;
                if caused {
                    variant.serialize_field("cause", cause)?;
                }
                if *cant_regenerate {
                    variant.serialize_field("cant_regenerate", cant_regenerate)?;
                }
                variant.end()
            }
            Self::Sacrifice { target } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 3, "Sacrifice", 1)?;
                variant.serialize_field("target", &RecordedExact(target))?;
                variant.end()
            }
            Self::CreateTokens {
                definition,
                controller,
                count,
                added,
                entry,
            } => {
                let mut variant = serializer.serialize_struct_variant(
                    "ProposedEvent",
                    4,
                    "CreateTokens",
                    4 + usize::from(added.is_some()),
                )?;
                variant.serialize_field("definition", definition)?;
                variant.serialize_field("controller", controller)?;
                variant.serialize_field("count", count)?;
                if let Some(added) = added {
                    variant.serialize_field("added", added)?;
                }
                variant.serialize_field("entry", entry)?;
                variant.end()
            }
            Self::CounterChange {
                provenance,
                target,
                kind,
                delta,
                by,
            } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 5, "CounterChange", 5)?;
                variant.serialize_field("provenance", provenance)?;
                variant.serialize_field("target", &RecordedExact(target))?;
                variant.serialize_field("kind", kind)?;
                variant.serialize_field("delta", delta)?;
                variant.serialize_field("by", by)?;
                variant.end()
            }
            Self::ZoneMove {
                object_id,
                from,
                to,
                entry,
            } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 6, "ZoneMove", 5)?;
                variant.serialize_field("card", object_id)?;
                variant.serialize_field("object", &RecordedExact(&from.map(|_| *object_id)))?;
                variant.serialize_field("from", from)?;
                variant.serialize_field("to", to)?;
                variant.serialize_field("entry", entry)?;
                variant.end()
            }
            Self::Draw { player, draw_step } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 8, "Draw", 2)?;
                variant.serialize_field("player", player)?;
                variant.serialize_field("draw_step", draw_step)?;
                variant.end()
            }
            Self::Connive {
                conniver,
                controller,
            } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 9, "Connive", 2)?;
                variant.serialize_field("conniver", &RecordedExact(&Some(*conniver)))?;
                variant.serialize_field("controller", controller)?;
                variant.end()
            }
            Self::Mill { player, count } => {
                let mut variant =
                    serializer.serialize_struct_variant("ProposedEvent", 10, "Mill", 2)?;
                variant.serialize_field("player", player)?;
                variant.serialize_field("count", count)?;
                variant.end()
            }
        }
    }
}

struct RecordedExact<'a, T>(&'a T);
impl<T: crate::state::game_object::ExactIds> serde::Serialize for RecordedExact<'_, T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        crate::state::game_object::exact(self.0, serializer)
    }
}

/// The definition namespace is part of identity: a static and a replacement
/// at index zero on the same object are different effects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ReplacementId {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub(crate) source: ObjectId,
    pub(crate) definition_index: usize,
    pub(crate) static_ability: bool,
    /// The timestamp of the resolved continuous effect that offers it
    /// (`Fleeting Flight`'s shield); absent for a printed replacement.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effect: Option<Timestamp>,
    /// An entrant can acquire a different own copy replacement at the same
    /// index (CR 616.1f). Other sources keep their battlefield identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) copy_definition: Option<CardDefId>,
}

/// What a [`ReplacementCandidate`] does when applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CandidateEffect {
    /// A replacement declared in rules data (printed, granted or a stack-departure term).
    Declared(ReplacementEffect),
    /// CR 716.3d: the resolving Adventure is exiled and its controller may cast the permanent.
    AdventureExile,
    /// CR 702.88a: the resolving rebound spell is exiled, then recast at its owner's next upkeep.
    ReboundExile,
}

impl CandidateEffect {
    pub(crate) fn declared(&self) -> Option<&ReplacementEffect> {
        match self {
            Self::Declared(effect) => Some(effect),
            Self::AdventureExile | Self::ReboundExile => None,
        }
    }
}

impl serde::Serialize for CandidateEffect {
    /// Scene tokens name the Adventure exile `ReplacementEffect::AdventureExile`.
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Declared(effect) => effect.serialize(serializer),
            Self::AdventureExile => {
                serializer.serialize_unit_variant("ReplacementEffect", 0, "AdventureExile")
            }
            Self::ReboundExile => {
                serializer.serialize_unit_variant("ReplacementEffect", 0, "ReboundExile")
            }
        }
    }
}

/// One replacement the affected player may apply. A printed replacement's
/// identity is its source object and definition index; a resolved
/// continuous effect's (`Fleeting Flight`'s shield) is the object it
/// protects and the effect's timestamp, so two shields, or a shield and the
/// creature's own printed replacement, stay distinct.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ReplacementCandidate {
    pub(crate) identity: ReplacementId,
    pub(crate) effect: CandidateEffect,
    #[serde(skip)]
    printed: bool,
    /// The spell or ability that created a resolved effect, kept after it
    /// left (last-known information); absent for a printed replacement.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) source_definition: Option<CardDefId>,
    /// Rules controller for a continuous-effect replacement. A player record
    /// uses the affected seat, independent of who created it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effect_controller: Option<PlayerId>,
}

impl ReplacementCandidate {
    /// A replacement printed at `definition_index` of the source's
    /// `replacement_effects`.
    fn printed(source: ObjectId, definition_index: usize, effect: ReplacementEffect) -> Self {
        Self::declared(
            source,
            definition_index,
            CandidateEffect::Declared(effect),
            true,
        )
    }

    fn declared(
        source: ObjectId,
        definition_index: usize,
        effect: CandidateEffect,
        printed: bool,
    ) -> Self {
        Self {
            identity: ReplacementId {
                source,
                definition_index,
                static_ability: false,
                effect: None,
                copy_definition: None,
            },
            effect,
            printed,
            source_definition: None,
            effect_controller: None,
        }
    }

    /// CR 716.3d: exile the resolving Adventure, ordered with the other rule replacements.
    fn adventure_exile(source: ObjectId, text: &[ReplacementEffect]) -> Self {
        Self::declared(source, text.len(), CandidateEffect::AdventureExile, false)
    }

    /// CR 702.88a: exile the resolving rebound spell, ordered with the other rule replacements.
    fn rebound_exile(source: ObjectId, text: &[ReplacementEffect]) -> Self {
        Self::declared(source, text.len() + 2, CandidateEffect::ReboundExile, false)
    }

    /// Rule replacements share the source's identity space but come after its
    /// effective replacement text. The offset distinguishes rules that can coexist.
    fn rule(
        source: ObjectId,
        text: &[ReplacementEffect],
        offset: usize,
        effect: ReplacementEffect,
    ) -> Self {
        Self {
            printed: false,
            ..Self::printed(source, text.len() + offset, effect)
        }
    }

    fn static_protection(source: ObjectId, slot: usize) -> Self {
        let mut candidate = Self::printed(source, slot, prevent_all_damage());
        candidate.identity.static_ability = true;
        candidate
    }

    /// A replacement placed on `object` by resolved continuous effect `record`,
    /// named for its source.
    fn effect_replacement(
        object: ObjectId,
        record: &ContinuousEffect,
        controller: PlayerId,
        effect: ReplacementEffect,
    ) -> Self {
        Self {
            identity: ReplacementId {
                source: object,
                definition_index: 0,
                static_ability: false,
                effect: Some(record.timestamp),
                copy_definition: None,
            },
            effect: CandidateEffect::Declared(effect),
            printed: false,
            source_definition: record.source,
            effect_controller: Some(controller),
        }
    }

    pub(crate) fn source(&self) -> ObjectId {
        self.identity.source
    }

    /// Whether the affected player may decline it.
    pub(crate) fn is_optional(&self) -> bool {
        self.effect
            .declared()
            .is_some_and(ReplacementEffect::is_optional)
    }

    fn damage_transform(&self) -> Option<&DamageTransform> {
        match self.effect.declared()? {
            ReplacementEffect::ModifyDamage { transform, .. } => Some(transform),
            _ => None,
        }
    }

    pub(crate) fn description(&self) -> String {
        let effect = match &self.effect {
            CandidateEffect::Declared(effect) => effect,
            CandidateEffect::AdventureExile => return "Exile on Adventure".into(),
            CandidateEffect::ReboundExile => return "Exile with rebound".into(),
        };
        match effect {
            ReplacementEffect::ExileOnResolve { counter } => {
                format!("Exile with a {} counter", counter_description(*counter))
            }
            ReplacementEffect::ExileInstead
            | ReplacementEffect::GraveyardInstead {
                to: ReplacementZone::Exile,
                ..
            } => "Exile instead".into(),
            ReplacementEffect::GraveyardInstead {
                to: ReplacementZone::OwnerLibrary { end, reveal },
                ..
            } => {
                let action = match end {
                    Some(LibraryEnd::Top) => "Put on top of owner's library",
                    Some(LibraryEnd::Bottom) => "Put on bottom of owner's library",
                    Some(LibraryEnd::BottomRandom) => {
                        "Put on bottom of owner's library in a random order"
                    }
                    Some(LibraryEnd::FromTop(_)) => "Put into owner's library from the top",
                    None => "Shuffle into owner's library",
                };
                if *reveal && end.is_none() {
                    format!("Reveal and {}", action.to_lowercase())
                } else {
                    action.into()
                }
            }
            ReplacementEffect::ModifyLifeGain {
                multiplier,
                additional,
                ..
            } => match (*multiplier, *additional) {
                (1, additional) => format!("Gain {additional} additional life"),
                (multiplier, 0) => format!("Gain {multiplier} times as much life"),
                (multiplier, additional) => {
                    format!("Gain {multiplier} times as much life plus {additional}")
                }
            },
            ReplacementEffect::ModifyMill {
                multiplier,
                additional,
                ..
            } => match (*multiplier, *additional) {
                (1, 1) => "Mill 1 additional card".into(),
                (1, additional) => format!("Mill {additional} additional cards"),
                (multiplier, 0) => format!("Mill {multiplier} times as many cards"),
                (multiplier, additional) => {
                    format!("Mill {multiplier} times as many cards plus {additional}")
                }
            },
            ReplacementEffect::ModifyDraw { additional, .. } => {
                format!("Draw {additional} additional cards")
            }
            ReplacementEffect::Regenerate => "Regenerate".into(),
            ReplacementEffect::ShieldDestruction => "Remove a shield counter".into(),
            ReplacementEffect::DestroyInstead { remove, .. } => format!(
                "Remove all {} counters and heal it instead of destroying it",
                crate::agent::ability_description::counter_description(*remove)
            ),
            // `functioning_replacements` hands out the wrapped replacement.
            ReplacementEffect::ActiveIf { .. } => "Apply a conditional replacement".into(),
            ReplacementEffect::Skip { .. } => "Skip it".into(),
            ReplacementEffect::DiscardedInstead { to, .. } => {
                format!(
                    "Discard into {} instead",
                    crate::agent::ability_description::zone_word(*to)
                )
            }
            ReplacementEffect::DrawInstead { .. } => "Replace the draw".into(),
            ReplacementEffect::ConniveInstead { .. } => "Replace the connive".into(),
            ReplacementEffect::ExileIfWouldDie { .. } => "Exile instead of dying".into(),
            ReplacementEffect::EntersPrepared => "Enter prepared".into(),
            ReplacementEffect::ModifyDamage {
                kind, transform, ..
            } => match transform {
                DamageTransform::PreventAll if *kind == DamageKind::Combat => {
                    "Prevent all combat damage".into()
                }
                DamageTransform::PreventAll => "Prevent all damage".into(),
                DamageTransform::PreventNext { .. } => "Prevent the next damage".into(),
                DamageTransform::Prevent(amount) => format!("Prevent {amount} damage"),
                DamageTransform::Double => "Double the damage".into(),
                DamageTransform::Triple => "Triple the damage".into(),
                DamageTransform::RedirectToSource => "Redirect the damage to this".into(),
                DamageTransform::RedirectToAttached => {
                    "Redirect the damage to the enchanted creature".into()
                }
                DamageTransform::PreventAndAddCounters { kind } => {
                    format!(
                        "Prevent the damage and put {} counters on this",
                        counter_description(*kind)
                    )
                }
                DamageTransform::HealPriorDamage => "Heal the permanent first".into(),
                DamageTransform::Add(_) => "Increase the damage".into(),
                DamageTransform::PreventAndRemoveCounters { kind, .. } => {
                    format!(
                        "Prevent the damage and remove {} counters",
                        counter_description(*kind)
                    )
                }
            },
            ReplacementEffect::EntersTapped { .. } | ReplacementEffect::EntersTappedUnless(_) => {
                "Enter tapped".into()
            }
            ReplacementEffect::EntersAttacking { .. } => "Enter tapped and attacking".into(),
            ReplacementEffect::EntersUntapped { .. } => "Enter untapped".into(),
            ReplacementEffect::Riot { .. } => "Riot: a +1/+1 counter or haste".into(),
            ReplacementEffect::EntersWithCounters {
                kind,
                count,
                tapped_if,
                ..
            } => {
                let count = describe_value(count);
                let tapped = tapped_if.as_deref().map_or_else(String::new, |condition| {
                    format!(" and enter tapped if {}", condition_text("it", condition))
                });
                let noun = if count == "1" { "counter" } else { "counters" };
                format!(
                    "Enter with {count} {} {noun}{tapped}",
                    counter_description(*kind)
                )
            }
            ReplacementEffect::UnspentManaBecomesRed => "Unspent mana becomes red".into(),
            ReplacementEffect::MultiplyTappedMana { multiplier, .. } => {
                format!("Mana from tapped permanents is multiplied by {multiplier}")
            }
            ReplacementEffect::ReplaceTokenCreation {
                with: TokenReplacement::Token(token),
                ..
            } => {
                let pack = default_content_pack();
                let name = pack
                    .token_id(token)
                    .and_then(|id| pack.definition(id))
                    .map_or(token.as_str(), |row| row.registry_name());
                format!("Create {name} tokens instead")
            }
            ReplacementEffect::ReplaceTokenCreation {
                with: TokenReplacement::CopyOfAttached,
                ..
            } => "Create copies of the enchanted permanent instead".into(),
            ReplacementEffect::MultiplyTokens { multiplier, .. } => {
                format!("Create {multiplier} times as many tokens")
            }
            ReplacementEffect::AddTokens { token, count, .. } => {
                let pack = default_content_pack();
                let name = pack
                    .token_id(token)
                    .and_then(|id| pack.definition(id))
                    .map_or(token.as_str(), |row| row.registry_name());
                format!("Create {count} additional {name} token")
            }
            ReplacementEffect::ModifyCounters {
                multiplier,
                additional,
                ..
            } => format!("Place {multiplier} times the counters, plus {additional}"),
            ReplacementEffect::AsEntersChoose { kind, .. } => {
                format!(
                    "{} as this enters",
                    crate::agent::ability_description::value_choice_description(kind)
                )
            }
            ReplacementEffect::AsTransforms(_) => "As this transforms".into(),
            ReplacementEffect::AsEntersMove { how, .. } => match how {
                How::Sacrificed => "Sacrifice permanents as this enters".into(),
                _ => "Exile cards as this enters".into(),
            },
            ReplacementEffect::EntersAsCopy { .. } => "Enter as a copy".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PendingEvent {
    pub event: ProposedEvent,
    /// Index of the original proposal; a creation's token entries keep its ordinal.
    pub(crate) ordinal: usize,
    pub(crate) sacrifice: Option<(ObjectId, PlayerId)>,
    pub(crate) applied: Vec<ReplacementId>,
    /// An optional copy replacement selected from a replacement order.
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_copy: Option<ReplacementId>,
    /// Only the last applied copy replacement supplies these counters.
    /// Merge them into the entry once all copy replacements are settled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) copy_counters: Option<Box<[(CounterKind, i32)]>>,
    /// Riot instances applied to this entry whose controller has yet to
    /// choose a counter or haste (CR 702.136a-b).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub(crate) riot_owed: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) second_card_first: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) entry_payment: Option<Box<crate::state::ability::PaymentCost>>,
    /// The objects chosen to be exiled or sacrificed as this permanent
    /// enters; `Some` once the choice is made.
    #[serde(
        serialize_with = "crate::state::game_object::exact",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) entry_moved: Option<Vec<ObjectId>>,
    /// The event commits nothing: prevented (CR 615.1a), replaced with nothing
    /// or another action (CR 614.6, 122.1c), or impossible (CR 303.4g).
    #[serde(rename = "prevented", skip_serializing_if = "std::ops::Not::not")]
    pub(crate) suppressed: bool,
    /// Damage prevented by `DamageTransform::PreventAndRemoveCounters`: the
    /// counters it removes and its "this way" trigger, committed with the batch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) counter_removal: Option<Box<ReplacedCounterRemoval>>,
    /// The regeneration shield spent on this destruction (CR 701.19a), by its
    /// record's timestamp; the permanent regenerates as the batch commits.
    #[serde(skip_serializing_if = "Option::is_none")]
    regeneration: Option<Timestamp>,
    /// Damage prevented by `DamageTransform::PreventAndAddCounters`: the
    /// counters it puts on the damaged permanent as the batch commits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) counter_gain: Option<(CounterKind, i32, Option<PlayerId>)>,
    /// The permanent healed by this replacement, even if a later replacement
    /// redirects the damage to a different recipient.
    #[serde(skip_serializing_if = "Option::is_none")]
    heal_prior: Option<ObjectId>,
    /// The instructions a draw replacement runs in place of this draw
    /// (CR 614.1a), as the replacement's source controller. Draws among them
    /// carry this event's applied replacements (CR 614.5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) instead: Option<Box<super::decision::EffectFrame>>,
    /// "When you do": the reflexive trigger an applied replacement creates
    /// once this event commits as replaced (CR 603.12).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reflexive: Option<Box<ReflexiveTrigger>>,
    /// Link the exiled card to the replacement's source and give its
    /// controller life as the move commits (`ExileIfWouldDie`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) exile_link: Option<Box<ExileLinkGain>>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ExileLinkGain {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub source: ObjectId,
    pub controller: PlayerId,
    pub linked: bool,
    pub gain_life: i32,
}

/// A reflexive trigger of a replacement's `source`, controlled by the
/// player who controlled it as the replacement applied.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ReflexiveTrigger {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub source: ObjectId,
    pub controller: PlayerId,
    pub effects: Vec<crate::state::ability::Effect>,
    /// The trigger's context, such as the graveyard card a copy chose.
    pub context: Option<Target>,
    /// The trigger's player, such as a prevented source's controller.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub player: Option<PlayerId>,
    /// The trigger's amount, such as the damage prevented.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub amount: i32,
}

impl EventBatch {
    /// The cards a replaced discard left on top of a library.
    pub(super) fn discards_into_library(&self, results: &[EventResult]) -> Vec<ObjectId> {
        self.events
            .iter()
            .zip(results)
            .filter(|(pending, _)| {
                matches!(&pending.event, ProposedEvent::ZoneMove { to: ZoneType::Library, entry, .. }
                    if entry.discard.is_some())
            })
            .flat_map(|(_, result)| result.arrivals())
            .collect()
    }
}

/// What a damage prevention removes instead (CR 615.1a). `source` owns the
/// replacement and its trigger; `amount` is the prevented damage.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ReplacedCounterRemoval {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub source: ObjectId,
    pub kind: CounterKind,
    pub amount: i32,
    pub then: Vec<crate::state::ability::Effect>,
    /// `DestroyInstead` also heals the permanent's marked damage (CR 120.6).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub heal: bool,
}

impl PendingEvent {
    fn retains_choice_state(&self) -> bool {
        self.suppressed
            || !self.applied.is_empty()
            || self.selected_copy.is_some()
            || self.second_card_first.is_some()
            || self.entry_moved.is_some()
            || matches!(&self.event, ProposedEvent::ZoneMove { entry, .. }
                if entry.chosen.is_some() || entry.attack_target.is_some() || entry.blocked_attacker.is_some() || entry.attached_to.is_some())
    }
}

/// A logical simultaneous event: its current proposals in their original order,
/// the cursor of the proposal awaiting a choice, and how the owning
/// instruction consumes the committed results. No proposal is committed while
/// another member still needs a replacement choice. Nothing on the board
/// changes between proposal and commit, so pre-event trigger sources and last
/// known information are read as the batch commits rather than retained.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct EventBatch {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub lifelink_proposed: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub has_mill: bool,
    pub events: Vec<PendingEvent>,
    pub cursor: usize,
    pub binding: EventBinding,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct EntryQuestion {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<ObjectId>,
    pub kind: crate::state::card::ValueChoiceKind,
}

impl EntryQuestion {
    pub(super) fn decision(self, game: &Game, player: PlayerId) -> Decision {
        use crate::{
            cards::{content_pack::default_content_pack, names::NameScope},
            state::card::ValueChoiceKind,
        };

        let end = match &self.kind {
            &ValueChoiceKind::CardName { filter } => {
                let names = default_content_pack().name_candidates();
                return Decision::NameCard {
                    player,
                    scope: names.scope(filter),
                    names,
                    after: super::decision::AfterNaming::Entry { question: self },
                };
            }
            ValueChoiceKind::Color => crate::state::mana::Color::COLORS.len(),
            ValueChoiceKind::Opponent => 1,
            ValueChoiceKind::NoncreatureCardType => CardType::NONCREATURE.len(),
            ValueChoiceKind::BasicLandType => crate::state::subtype::BASIC_LAND_TYPES.len(),
            ValueChoiceKind::CreatureType => crate::state::subtype::creature_type_names().len(),
            ValueChoiceKind::LorwynCreatureType => {
                crate::state::subtype::LORWYN_CREATURE_TYPES.len()
            }
            &ValueChoiceKind::Number { min, max } => usize::from(max.saturating_sub(min)) + 1,
            ValueChoiceKind::LifeToPay => game.life_budget(player).most_payable() as usize + 1,
            ValueChoiceKind::Parity => crate::state::permanent::Parity::ALL.len(),
            ValueChoiceKind::Riot => 2,
            ValueChoiceKind::AnchorWord(words) => words.len(),
        };
        Decision::ChooseEntryValue {
            player,
            question: self,
            scope: NameScope {
                start: 0,
                end,
                filter: crate::state::card::NameFilter::Any,
            },
            bid: None,
        }
    }
}

/// A question on one member of a simultaneous event.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MemberQuestion {
    member: usize,
    /// Entrants can be offered in OrderEntryChoices.
    object: Option<ObjectId>,
    pub(crate) decision: Decision,
    look_at_opponent_hand: bool,
}

impl MemberQuestion {
    pub(crate) fn entrant(&self) -> ObjectId {
        self.object
            .expect("OrderEntryChoices contains only entrants")
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn event<'a>(&self, batch: &'a EventBatch) -> &'a ProposedEvent {
        &batch.events[self.member].event
    }
}

impl EventBatch {
    /// One riot instance answered (CR 702.136a): a +1/+1 counter, which the
    /// counter-placement replacements then see (CR 122.6), or indefinite haste.
    pub(crate) fn answer_riot(&mut self, counter: bool, controller: PlayerId) {
        self.events[self.cursor].riot_owed -= 1;
        let entry = self.cursor_entry_mut();
        if counter {
            entry.counters.change(CounterKind::PlusOnePlusOne, 1);
            return;
        }
        let modifications = entry.entry_modifications.get_or_insert_with(|| {
            Arc::new(EntryModifications {
                modifications: Vec::new(),
                source: None,
                controller,
            })
        });
        Arc::make_mut(modifications)
            .modifications
            .push(Modification::AddKeywords(crate::state::card::Keywords::of(
                &[Keyword::Haste],
            )));
    }

    /// The entry of the zone move at the cursor, which an entry payment,
    /// attachment or entry choice answers.
    pub(crate) fn cursor_entry_mut(&mut self) -> &mut ZoneEntry {
        let ProposedEvent::ZoneMove { entry, .. } = &mut self.events[self.cursor].event else {
            unreachable!("entry answers belong to a zone move")
        };
        entry
    }

    /// Every object a pending move takes out of a zone, with its source,
    /// destination and entry. Its zone membership stays fixed until commit.
    pub(crate) fn pending_movers(
        &self,
    ) -> impl Iterator<Item = (ObjectId, ZoneType, ZoneType, &ZoneEntry)> {
        Self::zone_movers(self.events.iter())
    }

    /// Moves paused on a choice or retaining state from replacement evaluation.
    pub(crate) fn evaluated_movers(
        &self,
    ) -> impl Iterator<Item = (ObjectId, ZoneType, ZoneType, &ZoneEntry)> {
        Self::zone_movers(
            self.events
                .iter()
                .enumerate()
                .filter(|(index, pending)| *index == self.cursor || pending.retains_choice_state())
                .map(|(_, pending)| pending),
        )
    }

    fn zone_movers<'a>(
        events: impl Iterator<Item = &'a PendingEvent>,
    ) -> impl Iterator<Item = (ObjectId, ZoneType, ZoneType, &'a ZoneEntry)> {
        events
            .filter(|pending| !pending.suppressed)
            .filter_map(|pending| match &pending.event {
                ProposedEvent::ZoneMove {
                    object_id,
                    from: Some(from),
                    to,
                    entry,
                } => Some((*object_id, *from, *to, entry)),
                _ => None,
            })
    }

    /// Choosing replacements for a face-up battlefield entry exposes the
    /// entering object; a face-down entry stays hidden (CR 708.2).
    pub(crate) fn public_entries(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.pending_movers()
            .filter(|(_, _, to, entry)| *to == ZoneType::Battlefield && !entry.is_face_down())
            .map(|(object, ..)| object)
    }
}

/// Whom a battlefield arrival enters attacking (CR 508.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum AttackingDestination {
    /// Any defender the controller could attack.
    AnyDefender,
    /// Only this player: no planeswalker or battle of theirs is offered.
    Player(PlayerId),
}

/// Which result of the interrupted instruction its frame consumes. Consequent
/// child batches never replace these results with their own moves.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum EventBinding {
    None,
    /// A `PutCounters` instruction: `Condition::CountersPut` reads whether any
    /// counter was placed.
    CountersPut,
    /// A `MoveCounters` instruction (CR 122.5): `EffectValue::CountersMovedThisWay`
    /// reads the counters actually removed from the source.
    CountersMoved,
    Moved {
        linked: Option<(
            crate::state::ability::LinkedAbilitySource,
            crate::state::ability::LinkedExile,
        )>,
        shuffle: bool,
        library_end: Option<crate::state::ability::LibraryEnd>,
        reveal: bool,
        /// Battlefield arrivals enter attacking (CR 508.4), `None` when they
        /// enter without attacking.
        #[serde(skip_serializing_if = "Option::is_none")]
        attacking: Option<AttackingDestination>,
    },
    ThisWay,
    Surveil,
    Countered {
        #[serde(serialize_with = "crate::state::game_object::exact")]
        by: Option<ObjectId>,
        /// The countered spells the instruction itself sends to exile
        /// ("exile it instead", CR 614.1a): only their exile arrivals are
        /// "that card". A spell some other replacement exiles is not one.
        #[serde(
            skip_serializing_if = "Vec::is_empty",
            serialize_with = "crate::state::game_object::exact"
        )]
        exiled: Vec<ObjectId>,
    },
    /// A Destroy instruction, including when its zone moves end in exile.
    Destroyed,
    /// Only sacrifices made by the resolving player bind the following instruction.
    OwnSacrifices,
    /// An exploit ability's sacrifice while `exploiter`, its source, is on
    /// the battlefield (CR 702.110b): the sacrifice is also an exploit.
    Exploit {
        #[serde(serialize_with = "crate::state::game_object::exact")]
        exploiter: ObjectId,
    },
    LifeLost,
    /// An exchange of life totals: only `player`'s own loss is "the life lost
    /// this way".
    LifeExchange {
        player: PlayerId,
    },
    Damage {
        result: Option<usize>,
    },
    /// State-based departures, simultaneous with opposing counter removal.
    Deaths,
    Combat,
    Shuffle {
        player: PlayerId,
    },
    Bending {
        player: PlayerId,
        kind: crate::flow::turn::Bending,
    },
    Created {
        attacking: bool,
    },
    /// An amass instruction's Army token (CR 701.47a); the instruction
    /// resumes to choose an Army only if one exists.
    Amass,
    /// A linked exile (Hama, Azula): `actor` exiles, so orders a melded pair
    /// (CR 713.8); `grantee` may cast each exiled arrival as `grant` allows
    /// while controlling `source`. Without a source the cards are only exiled.
    ExileLinked {
        actor: PlayerId,
        grantee: PlayerId,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        source: Option<ObjectId>,
        until: crate::state::permission::PlayDuration,
        terms: Box<crate::state::permission::PlayTerms>,
    },
    /// Milled cards can be followed only into a public zone (CR 701.17c).
    Milled,
    /// One draw of a draw instruction, followed by the draws it still owes
    /// in player order as (player, remaining count) runs. `start` is each
    /// seat's draw count when the instruction began ("cards drawn this way").
    Draw {
        owed: VecDeque<(PlayerId, usize)>,
        start: [u32; 2],
        /// Replacements of the whole instruction, which cannot apply again
        /// to a player's draws or anything that replaces them (CR 614.5).
        #[serde(skip_serializing_if = "Vec::is_empty")]
        applied: Vec<(PlayerId, ReplacementId)>,
    },
    /// One creature's connive: the event's replacement instructions run
    /// instead, or else the connive instructions themselves.
    Connive,
}

impl EventBinding {
    /// The player performing the batch's instruction, when it is not the
    /// effect's controller.
    pub(crate) fn actor(&self) -> Option<PlayerId> {
        match self {
            EventBinding::ExileLinked { actor, .. } => Some(*actor),
            _ => None,
        }
    }
}

/// One member's outcome, in the order of the batch's events.
#[derive(Debug, Default)]
pub(crate) struct EventResult {
    pub committed: bool,
    /// Signed difference of the committed life totals for a LifeChange member.
    pub life_delta: i32,
    pub transition: Option<Transition>,
    /// Draw order for library placement is independent of which card carried the meld.
    pub meld_partner_first: bool,
    pub excess_damage: Option<i32>,
    pub combat_damage: Option<(ObjectId, u32)>,
    pub combat_hit: Option<crate::flow::event::CombatPlayerHit>,
}

impl EventResult {
    fn from_transition(transition: Option<Transition>) -> Self {
        Self {
            committed: transition.is_some(),
            transition,
            ..Default::default()
        }
    }

    pub(super) fn departed(&self) -> Option<DepartedObject> {
        self.transition.as_ref()?.departed
    }

    pub fn arrivals(&self) -> impl DoubleEndedIterator<Item = ObjectId> {
        let mut arrivals = self.transition.as_ref().map_or([None; 2], |moved| {
            [
                Some(moved.arrival.id()),
                moved.meld_arrival.as_ref().map(LatestAppearance::id),
            ]
        });
        if self.meld_partner_first {
            arrivals.swap(0, 1);
        }
        arrivals.into_iter().flatten()
    }
}

pub(crate) enum BatchProgress {
    Decision(Box<Decision>),
    /// Every member committed. Cards returning as a linked exile ends are
    /// consequences of the committed event: a new simultaneous event the
    /// caller runs next, which never replaces these results.
    Complete {
        results: Vec<EventResult>,
        followups: Vec<ProposedEvent>,
    },
}

/// One proposed entry for this replacement round. Its terms may change on the
/// next round. Build its layer inputs only when a question reads them.
struct ProspectiveEntry<'a> {
    game: &'a Game,
    object: ObjectId,
    from: Option<ZoneType>,
    entry: &'a ZoneEntry,
    projected: std::cell::OnceCell<Option<Box<EnteringPermanent>>>,
    replacement_view: std::cell::OnceCell<Arc<Characteristics>>,
}

impl<'a> ProspectiveEntry<'a> {
    /// The view of a proposed battlefield entry, if `event` is one.
    fn of(game: &'a Game, event: &'a ProposedEvent) -> Option<Self> {
        match event {
            ProposedEvent::ZoneMove {
                object_id,
                from,
                to: ZoneType::Battlefield,
                entry,
            } => Some(Self {
                game,
                object: *object_id,
                from: *from,
                entry,
                projected: Default::default(),
                replacement_view: Default::default(),
            }),
            _ => None,
        }
    }

    fn permanent(&self) -> Option<&EnteringPermanent> {
        self.projected
            .get_or_init(|| {
                EnteringPermanent::new(self.game, self.object, self.from, self.entry).map(Box::new)
            })
            .as_deref()
    }

    fn replacement_view(&self) -> Option<(&EnteringPermanent, &Characteristics)> {
        let permanent = self.permanent()?;
        let view = self.replacement_view.get_or_init(|| {
            self.game
                .entering_characteristics(permanent, EntryMoment::Replacement)
        });
        Some((permanent, view))
    }

    fn matches(&self, predicate: &CardPredicate, source: ObjectId) -> bool {
        if predicate.only_card_types() {
            if let Some(types) = self
                .permanent()
                .and_then(|p| p.unmodified_types(self.game, EntryMoment::Replacement))
            {
                return predicate.matches_card_types(|ty| types.types.contains(&ty));
            }
        }
        self.replacement_view()
            .is_some_and(|(permanent, view)| permanent.matches(self.game, predicate, source, view))
    }

    /// CR 614.12, 702.145b. Read daybound on the prospective face after
    /// copy effects, entry counters and continuous effects have applied.
    fn enters_transformed_at_night(&self) -> bool {
        if self.entry.face != EntryFace::Front
            || self.game.state.turn.day_night != Some(DayNight::Night)
        {
            return false;
        }
        let card = self.game.state.entry_object(self.object);
        card.is_card()
            && default_content_pack().transforming_faces(card).is_some()
            && self
                .replacement_view()
                .is_some_and(|(_, view)| view.keywords.has(Keyword::Daybound))
    }

    fn arrives_as_creature(&self) -> bool {
        self.permanent().is_some_and(|permanent| {
            if let Some(types) = permanent.unmodified_types(self.game, EntryMoment::Arrival) {
                return types.types.contains(&CardType::Creature);
            }
            self.game
                .entering_characteristics(permanent, EntryMoment::Arrival)
                .is_creature()
        })
    }
}

type ReplacementSource<'a> = (ObjectId, PlayerId, usize, &'a ReplacementEffect);

fn matching_sources<'a>(
    sources: impl Iterator<Item = ReplacementSource<'a>> + 'a,
    applies: impl Fn(ObjectId, PlayerId, &ReplacementEffect) -> bool + 'a,
) -> impl Iterator<Item = ReplacementCandidate> + 'a {
    sources.filter_map(move |(source, seat, index, effect)| {
        applies(source, seat, effect)
            .then(|| ReplacementCandidate::printed(source, index, effect.clone()))
    })
}

fn matching_records<'a>(
    records: impl Iterator<Item = &'a ContinuousEffect> + 'a,
    frame: impl Fn(&ContinuousEffect) -> Option<(ObjectId, PlayerId)> + 'a,
    applies: impl Fn(ObjectId, PlayerId, &ReplacementEffect) -> bool + 'a,
) -> impl Iterator<Item = ReplacementCandidate> + 'a {
    records.filter_map(move |record| {
        let Modification::Replacement(effect) = &record.modification else {
            return None;
        };
        let (source, controller) = frame(record)?;
        applies(source, controller, effect).then(|| {
            ReplacementCandidate::effect_replacement(source, record, controller, (**effect).clone())
        })
    })
}

/// What makes two replacement candidates interchangeable: applying either one
/// leaves the same event and the same replacements applicable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DuplicateFoldKey {
    PreventAll,
    Regenerate,
    Double,
    Triple,
    Prevent(u32),
    AddFixed(i32),
    LifeGain {
        multiplier: i32,
        additional: i32,
    },
    Mill {
        multiplier: i32,
        additional: i32,
    },
    Tokens(i32),
    Counters {
        kind: Option<CounterKind>,
        multiplier: i32,
        additional: i32,
    },
}

fn duplicate_fold_key(
    event: &ProposedEvent,
    effect: &ReplacementEffect,
) -> Option<DuplicateFoldKey> {
    use DamageTransform::*;
    match (event, effect) {
        // CR 701.19a: any one shield saves it and leaves the others unspent.
        (ProposedEvent::Destroy { .. }, ReplacementEffect::Regenerate) => {
            Some(DuplicateFoldKey::Regenerate)
        }
        (ProposedEvent::Damage { .. }, ReplacementEffect::ModifyDamage { transform, .. }) => {
            match transform {
                PreventAll => Some(DuplicateFoldKey::PreventAll),
                Double => Some(DuplicateFoldKey::Double),
                Triple => Some(DuplicateFoldKey::Triple),
                Prevent(amount) => Some(DuplicateFoldKey::Prevent(*amount)),
                Add(value) => match **value {
                    EffectValue::Fixed(n) => Some(DuplicateFoldKey::AddFixed(n.max(0))),
                    _ => None,
                },
                RedirectToSource
                | RedirectToAttached
                | HealPriorDamage
                | PreventAndAddCounters { .. }
                | PreventAndRemoveCounters { .. }
                | PreventNext { .. } => None,
            }
        }
        (
            ProposedEvent::LifeChange { .. },
            ReplacementEffect::ModifyLifeGain {
                multiplier,
                additional,
                ..
            },
        ) => Some(DuplicateFoldKey::LifeGain {
            multiplier: *multiplier,
            additional: *additional,
        }),
        (
            ProposedEvent::Mill { .. },
            ReplacementEffect::ModifyMill {
                multiplier,
                additional,
                ..
            },
        ) => Some(DuplicateFoldKey::Mill {
            multiplier: *multiplier,
            additional: *additional,
        }),
        (
            ProposedEvent::CreateTokens { .. },
            ReplacementEffect::MultiplyTokens { multiplier, .. },
        ) => Some(DuplicateFoldKey::Tokens((*multiplier).max(0))),
        (
            ProposedEvent::CounterChange { .. },
            ReplacementEffect::ModifyCounters {
                multiplier,
                additional,
                ..
            },
        ) => Some(DuplicateFoldKey::Counters {
            kind: None,
            multiplier: *multiplier,
            additional: *additional,
        }),
        (
            ProposedEvent::ZoneMove {
                to: ZoneType::Battlefield,
                entry,
                ..
            },
            ReplacementEffect::ModifyCounters {
                kind,
                multiplier,
                additional,
                ..
            },
        ) => {
            // A wildcard and a single-kind modifier touch different subsets
            // once several kinds are being placed.
            let several = entry.counters.iter().filter(|(_, n)| *n > 0).count() > 1;
            Some(DuplicateFoldKey::Counters {
                kind: if several { *kind } else { None },
                multiplier: *multiplier,
                additional: *additional,
            })
        }
        _ => None,
    }
}

/// Keep one candidate per class of identical commutative replacements, so the
/// ordering prompt only offers genuinely different choices. A pool folds only
/// when no member can change what another matches; anything unknown fails
/// closed.
fn fold_duplicate_candidates(event: &ProposedEvent, candidates: &mut Vec<ReplacementCandidate>) {
    if candidates.len() < 2 {
        return;
    }
    let pool_is_safe = match event {
        // A redirect can change which copies still match the new recipient.
        ProposedEvent::Damage { .. } => candidates.iter().all(|candidate| {
            use DamageTransform::*;
            match candidate.damage_transform() {
                Some(RedirectToSource | RedirectToAttached) | None => false,
                Some(
                    Double
                    | Triple
                    | Add(_)
                    | Prevent(_)
                    | PreventAll
                    | HealPriorDamage
                    | PreventAndAddCounters { .. }
                    | PreventAndRemoveCounters { .. }
                    | PreventNext { .. },
                ) => true,
            }
        }),
        ProposedEvent::LifeChange { .. } => candidates.iter().all(|c| {
            matches!(
                c.effect,
                CandidateEffect::Declared(ReplacementEffect::ModifyLifeGain { .. })
            )
        }),
        ProposedEvent::Mill { .. } => candidates.iter().all(|c| {
            matches!(
                c.effect,
                CandidateEffect::Declared(ReplacementEffect::ModifyMill { .. })
            )
        }),
        ProposedEvent::CreateTokens { .. } => candidates.iter().all(|c| {
            matches!(
                c.effect,
                CandidateEffect::Declared(
                    ReplacementEffect::MultiplyTokens { .. }
                        | ReplacementEffect::AddTokens { .. }
                        | ReplacementEffect::ReplaceTokenCreation {
                            with: TokenReplacement::Token(_),
                            optional: false,
                            ..
                        }
                )
            )
        }),
        ProposedEvent::CounterChange { .. }
        | ProposedEvent::ZoneMove {
            to: ZoneType::Battlefield,
            ..
        } => candidates.iter().all(|c| {
            matches!(
                c.effect,
                CandidateEffect::Declared(ReplacementEffect::ModifyCounters { .. })
            )
        }),
        _ => false,
    };
    let mut seen: smallvec::SmallVec<[DuplicateFoldKey; 8]> = smallvec::SmallVec::new();
    candidates.retain(|candidate| {
        let Some(key) = candidate
            .effect
            .declared()
            .and_then(|effect| duplicate_fold_key(event, effect))
        else {
            return true;
        };
        // PreventAll ends replacement outright, so a redirect cannot change it.
        if !pool_is_safe && key != DuplicateFoldKey::PreventAll {
            return true;
        }
        if seen.contains(&key) {
            return false;
        }
        seen.push(key);
        true
    });
}

fn prevent_all_damage() -> ReplacementEffect {
    ReplacementEffect::ModifyDamage {
        source: DamageSource::any(),
        recipient: DamageRecipient::any(),
        kind: DamageKind::Any,
        transform: DamageTransform::PreventAll,
    }
}

impl Game {
    pub(super) fn discard_proposal(&self, object: ObjectId, cause: DiscardCause) -> ProposedEvent {
        self.zone_move_proposal(
            object,
            ZoneType::Graveyard,
            ZoneEntry {
                discard: Some(cause),
                ..Default::default()
            },
        )
    }

    pub(crate) fn discard_batch(
        &self,
        binding: EventBinding,
        cause: DiscardCause,
        objects: impl IntoIterator<Item = ObjectId>,
    ) -> EventBatch {
        self.event_batch(
            binding,
            objects
                .into_iter()
                .map(|object| self.discard_proposal(object, cause)),
        )
    }

    pub(super) fn manifest_batch(
        &self,
        object: ObjectId,
        controller: PlayerId,
        library_departure: LibraryDeparture,
    ) -> EventBatch {
        let event = self.zone_move_proposal(
            object,
            ZoneType::Battlefield,
            ZoneEntry {
                library_departure,
                ..ZoneEntry::manifested(controller)
            },
        );
        self.event_batch(EventBinding::None, [event])
    }

    /// A draw or connive inside replacement instructions inherits the replacements
    /// already applied to the original event (CR 614.5).
    pub(super) fn event_with_inherited_replacements(
        &self,
        frame: &EffectFrame,
        binding: EventBinding,
        event: Option<ProposedEvent>,
    ) -> EventBatch {
        let mut batch = self.event_batch(binding, event);
        if let (Some(applied), Some(event)) =
            (&frame.applied_replacements, batch.events.first_mut())
        {
            event.applied.clone_from(applied);
        }
        batch
    }

    pub(crate) fn event_batch(
        &self,
        binding: EventBinding,
        events: impl IntoIterator<Item = ProposedEvent>,
    ) -> EventBatch {
        let mut has_mill = false;
        let events = events
            .into_iter()
            .enumerate()
            .filter_map(|(ordinal, event)| {
                let pending = self.pending_event(ordinal, event)?;
                has_mill |= matches!(pending.event, ProposedEvent::Mill { .. });
                Some(pending)
            })
            .collect();
        EventBatch {
            lifelink_proposed: false,
            has_mill,
            events,
            cursor: 0,
            binding,
        }
    }

    /// A current proposal ready for replacement. A sacrifice becomes the
    /// graveyard move it causes. So does a destruction nothing can replace; one
    /// that can be (CR 701.19, 122.1c) stays proposed until those replacements
    /// are settled. An indestructible permanent is not destroyed (CR 702.12b).
    fn pending_event(&self, ordinal: usize, mut event: ProposedEvent) -> Option<PendingEvent> {
        if !self.proposal_is_current(&event) {
            return None;
        }
        let mut sacrifice = None;
        match event {
            ProposedEvent::Destroy {
                target,
                cause,
                cant_regenerate,
            } => {
                let id = self.lookup_current_permanent(target).ok()?;
                if self
                    .characteristics(id)
                    .keywords
                    .has(Keyword::Indestructible)
                {
                    return None;
                }
                if self
                    .destruction_replacements(target, cause, cant_regenerate)
                    .is_empty()
                {
                    event = self.destroyed_move(target)?;
                }
            }
            ProposedEvent::Sacrifice { target } => {
                let id = self.lookup_current_permanent(target).ok()?;
                let permanent = self.state.permanents[id].as_ref()?;
                sacrifice = Some((permanent.object, permanent.controller));
                event = self.destroyed_move(target)?;
            }
            _ => {}
        }
        Some(PendingEvent {
            event,
            ordinal,
            sacrifice,
            applied: Vec::new(),
            selected_copy: None,
            copy_counters: None,
            riot_owed: 0,
            second_card_first: None,
            entry_payment: None,
            entry_moved: None,
            suppressed: false,
            counter_removal: None,
            regeneration: None,
            counter_gain: None,
            heal_prior: None,
            instead: None,
            reflexive: None,
            exile_link: None,
        })
    }

    /// The battlefield-to-graveyard move a destruction or sacrifice causes
    /// (CR 701.8a, 701.21a). Its destination is still open to replacement.
    fn destroyed_move(&self, target: ObjectId) -> Option<ProposedEvent> {
        let id = self.lookup_current_permanent(target).ok()?;
        Some(ProposedEvent::ZoneMove {
            object_id: self.state.permanents[id].as_ref()?.object,
            from: Some(ZoneType::Battlefield),
            to: ZoneType::Graveyard,
            entry: ZoneEntry::default(),
        })
    }

    /// What can be applied instead of destroying `target`: each regeneration
    /// shield on it and, against an effect, its shield counters.
    fn destruction_replacements(
        &self,
        target: ObjectId,
        cause: EventCause,
        cant_regenerate: bool,
    ) -> Vec<ReplacementCandidate> {
        let Ok(id) = self.lookup_current_permanent(target) else {
            return Vec::new();
        };
        let Some(permanent) = &self.state.permanents[id] else {
            return Vec::new();
        };
        let object = permanent.object;
        let mut out = Vec::new();
        if cause == EventCause::Effect && permanent.counter_count(CounterKind::Shield) > 0 {
            out.push(ReplacementCandidate::rule(
                object,
                &self.copiable_printed(object).replacement_effects,
                0,
                ReplacementEffect::ShieldDestruction,
            ));
        }
        if !cant_regenerate && self.state.effects.has_replacement() {
            out.extend(matching_records(
                self.state.effects.on(object),
                |_| Some((object, permanent.controller)),
                |_, _, effect| matches!(effect, ReplacementEffect::Regenerate),
            ));
        }
        out.extend(
            self.matching_replacements(None, |source, controller, effect| {
                let ReplacementEffect::DestroyInstead {
                    whose,
                    predicate,
                    another,
                    ..
                } = effect
                else {
                    return false;
                };
                !(*another && source == object)
                    && whose.matches(controller, permanent.controller, || {
                        Some(self.state[object].owner)
                    })
                    && self.object_matches_predicate(object, predicate, Asker::Source(source))
            }),
        );
        out
    }

    fn prepare_event_members(
        &mut self,
        batch: &mut EventBatch,
        effect_controller: Option<PlayerId>,
    ) -> Option<Decision> {
        // What other entrants of this event have already chosen to give up.
        let taken: Vec<ObjectId> = batch
            .events
            .iter()
            .filter_map(|other| other.entry_moved.as_deref())
            .flatten()
            .copied()
            .collect();
        loop {
            let mut questions = Vec::new();
            while batch.cursor < batch.events.len() {
                let member = batch.cursor;
                let pending = &mut batch.events[member];
                if let Some(question) = self.member_question(
                    member,
                    pending,
                    &batch.binding,
                    effect_controller,
                    &taken,
                    |_, _| true,
                ) {
                    questions.push(question);
                } else if let ProposedEvent::CreateTokens {
                    definition,
                    controller,
                    count,
                    added,
                    entry,
                } = &pending.event
                {
                    // CR 616.1g: replace the creation with its entries only after
                    // its own replacements finish. Earlier question indices stay valid.
                    let ordinal = pending.ordinal;
                    let mut entries = self.allocate_tokens(definition, *controller, *count, entry);
                    for (source, extra) in added.as_deref().into_iter().flatten() {
                        entries.extend(self.allocate_tokens(source, *controller, *extra, entry));
                    }
                    batch.events.splice(
                        member..=member,
                        entries
                            .into_iter()
                            .filter_map(|event| self.pending_event(ordinal, event)),
                    );
                    continue;
                }
                batch.cursor += 1;
            }
            if !questions.is_empty() {
                return self.next_question(batch, questions);
            }
            if !batch.has_mill {
                return None;
            }
            self.expand_mills(batch);
        }
    }

    /// CR 616.1g: once no member of the batch has a mill replacement left to
    /// choose, each mill becomes the moves of the top cards of its library, and
    /// those moves get their own replacements. Reading the libraries only now
    /// keeps every unseen card out of the batch while a choice is pending.
    #[cold]
    #[inline(never)]
    fn expand_mills(&mut self, batch: &mut EventBatch) {
        batch.has_mill = false;
        let events = std::mem::take(&mut batch.events);
        for pending in events {
            let ProposedEvent::Mill { player, count } = pending.event else {
                batch.events.push(pending);
                continue;
            };
            let count = if pending.suppressed {
                0
            } else {
                count.max(0) as usize
            };
            for object in self.library_top_objects(player, count) {
                let event =
                    self.zone_move_proposal(object, ZoneType::Graveyard, ZoneEntry::library_top());
                batch
                    .events
                    .extend(self.pending_event(pending.ordinal, event));
            }
        }
        batch.cursor = 0;
    }

    /// Inspect the unfiltered round before choosing or applying a replacement.
    /// Normal play supplies a no-op observer. Conformance may stop a bad round.
    pub(crate) fn member_question(
        &mut self,
        member: usize,
        pending: &mut PendingEvent,
        binding: &EventBinding,
        effect_controller: Option<PlayerId>,
        taken: &[ObjectId],
        mut inspect: impl FnMut(&PendingEvent, &[ReplacementCandidate]) -> bool,
    ) -> Option<MemberQuestion> {
        loop {
            // Nothing can replace a prevented event. A shielded or
            // regenerated destruction is no graveyard move (CR 614.6).
            if pending.suppressed {
                return None;
            }
            // Rebuilt each round: an applied replacement changes the entry.
            let entering = ProspectiveEntry::of(self, &pending.event);
            let mut candidates = self.collect_replacements(&pending.event, entering.as_ref());
            if !inspect(pending, &candidates) {
                return None;
            }
            candidates.retain(|candidate| !pending.applied.contains(&candidate.identity));
            let mut copy_choices = self.entry_copy_choices(pending, &candidates);
            if let [(candidate, models)] = copy_choices.as_mut_slice() {
                if let Some(models) = models.take() {
                    let object = candidate.identity.source;
                    return Some(MemberQuestion {
                        member,
                        object: Some(object),
                        decision: Decision::EnterAsCopy {
                            player: self.affected_player(&pending.event),
                            object_id: object,
                            candidates: models,
                            replacement_index: candidate.identity.definition_index,
                        },
                        look_at_opponent_hand: false,
                    });
                }
            }
            // Every destruction replacement spends the event, so one that is
            // left unreplaced has none to apply.
            if let ProposedEvent::Destroy { target, .. } = pending.event {
                if candidates.is_empty() {
                    pending.event = self.destroyed_move(target)?;
                    continue;
                }
            }
            let eligible = if copy_choices.is_empty() {
                if let Some(counters) = pending.copy_counters.take() {
                    let ProposedEvent::ZoneMove { entry, .. } = &mut pending.event else {
                        unreachable!("copy counters belong to a zone move");
                    };
                    for &(kind, count) in &*counters {
                        entry.counters.change(kind, count);
                    }
                    continue;
                }
                // CR 616.1d: after any copy, a daybound card entering at night
                // enters transformed, so later replacements see that face. Each
                // applied replacement loops back here, so one that grants
                // daybound is seen too.
                if entering
                    .as_ref()
                    .is_some_and(ProspectiveEntry::enters_transformed_at_night)
                {
                    let ProposedEvent::ZoneMove { entry, .. } = &mut pending.event else {
                        unreachable!("an entry belongs to a zone move");
                    };
                    entry.face = EntryFace::Transformed;
                    continue;
                }
                if let Some(entering) = &entering {
                    if let Some(question) = self.entry_question(member, entering, pending, taken) {
                        return Some(question);
                    }
                    // CR 702.136b: collect Riot instances after copy, face and
                    // entry choices settle the entrant's characteristics.
                    if let Some(riot) = candidates.iter().find(|c| {
                        matches!(
                            c.effect,
                            CandidateEffect::Declared(ReplacementEffect::Riot { .. })
                        )
                    }) {
                        self.apply_replacement(pending, riot);
                        continue;
                    }
                    if pending.riot_owed > 0 {
                        let object = entering.object;
                        return Some(MemberQuestion {
                            member,
                            object: Some(object),
                            decision: EntryQuestion {
                                object: Some(object),
                                kind: crate::state::card::ValueChoiceKind::Riot,
                            }
                            .decision(self, self.entry_controller(object, entering.entry)),
                            look_at_opponent_hand: false,
                        });
                    }
                }
                candidates.retain(|c| {
                    !matches!(
                        c.effect,
                        CandidateEffect::Declared(ReplacementEffect::EntersAsCopy { .. })
                    )
                });
                // CR 616.1g: finish replacing the entry before replacing the
                // counter placement it contains.
                if entering.is_some()
                    && candidates.iter().any(|c| {
                        !matches!(
                            c.effect,
                            CandidateEffect::Declared(ReplacementEffect::ModifyCounters { .. })
                        )
                    })
                {
                    candidates.retain(|c| {
                        !matches!(
                            c.effect,
                            CandidateEffect::Declared(ReplacementEffect::ModifyCounters { .. })
                        )
                    });
                }
                fold_duplicate_candidates(&pending.event, &mut candidates);
                candidates
            } else {
                copy_choices
                    .into_iter()
                    .map(|(candidate, _)| candidate.clone())
                    .collect()
            };
            let entry_object = entering.as_ref().map(|entry| entry.object);
            let decision = match eligible.as_slice() {
                [] => {
                    let mut choice = self.meld_order_choice(pending, effect_controller);
                    if choice.is_none() {
                        let attack = entering.as_ref().and_then(|entry| {
                            let (player, defenders) =
                                self.attacking_entry_defenders(binding, entry)?;
                            Some((entry.object, player, defenders))
                        });
                        if let Some((object, player, defenders)) = attack {
                            if defenders.len() > 1 {
                                choice = Some(Decision::EnterAttacking {
                                    player,
                                    object,
                                    defenders,
                                });
                            } else {
                                let ProposedEvent::ZoneMove { entry, .. } = &mut pending.event
                                else {
                                    unreachable!("an attacking entry is a zone move");
                                };
                                entry.attack_target = defenders.first().copied();
                            }
                        }
                    }
                    let choice = choice.or_else(|| self.enter_attached_choice(pending));
                    if pending.suppressed {
                        if let ProposedEvent::ZoneMove {
                            object_id,
                            from: Some(ZoneType::Stack),
                            ..
                        } = pending.event
                        {
                            pending.event = self.zone_move_proposal(
                                object_id,
                                ZoneType::Graveyard,
                                ZoneEntry::default(),
                            );
                            pending.suppressed = false;
                            continue;
                        }
                    }
                    choice?
                }
                [candidate] if !candidate.is_optional() => {
                    self.apply_replacement(pending, candidate);
                    continue;
                }
                _ => Decision::OrderReplacement {
                    player: self.affected_player(&pending.event),
                    candidates: eligible,
                },
            };
            return Some(MemberQuestion {
                member,
                object: entry_object,
                decision,
                look_at_opponent_hand: false,
            });
        }
    }

    fn next_question(
        &mut self,
        batch: &mut EventBatch,
        mut questions: Vec<MemberQuestion>,
    ) -> Option<Decision> {
        // CR 101.4: the active player makes their choices first.
        let active = self.active_player();
        if questions.iter().any(|q| q.decision.player() == active) {
            questions.retain(|q| q.decision.player() == active);
        }

        // Replacement orders, attackers’ defenders and attachments are
        // local to each entrant. Other offers keep the same candidates until
        // the batch commits.
        if questions.iter().any(|q| {
            q.object.is_some()
                && !matches!(
                    q.decision,
                    Decision::OrderReplacement { .. }
                        | Decision::EnterAttacking { .. }
                        | Decision::AttachOnEntry { .. }
                )
        }) {
            questions.retain(|q| q.object.is_some());
            if questions.len() > 1 {
                return Some(Decision::OrderEntryChoices {
                    player: questions[0].decision.player(),
                    questions,
                });
            }
        }
        Some(self.begin_member_question(batch, questions.into_iter().next()?))
    }

    /// CR 701.19a: spend the shield, remove all damage, tap the permanent and
    /// remove it from combat.
    fn regenerate(&mut self, target: ObjectId, shield: Timestamp) {
        let Ok(id) = self.lookup_current_permanent(target) else {
            return;
        };
        self.state.effects.retain(|record| {
            record.timestamp != shield || record.affected != Affected::Object(target)
        });
        self.state.clear_damage(id);
        // The rest of a mass destruction stays one simultaneous event.
        self.tap_in_batch(id, false);
        self.remove_permanent_from_combat(id);
    }

    pub(crate) fn advance_event_batch(
        &mut self,
        batch: &mut EventBatch,
        effect_controller: Option<PlayerId>,
    ) -> BatchProgress {
        // Earlier instructions and paid tap/life costs happened before this
        // proposal. Match them while their sources still exist; committing a
        // sacrifice must not erase the source's already-earned tap trigger.
        self.process_game_events();
        // Answered replacements and entry values live on their members. Revisit
        // those members after a choice: copying can supply another entry rule.
        batch.cursor = 0;
        loop {
            if let Some(decision) = self.prepare_event_members(batch, effect_controller) {
                return BatchProgress::Decision(Box::new(decision));
            }
            if batch.lifelink_proposed {
                break;
            }
            let consequences = self.damage_consequences(&batch.events);
            if consequences.is_empty() {
                break;
            }
            batch.lifelink_proposed = true;
            for event in consequences {
                if let Some(pending) = self.pending_event(batch.events.len(), event) {
                    batch.events.push(pending);
                }
            }
        }
        // Every member is ready. The board has not changed since the
        // proposals were made, so leave-the-battlefield abilities and last
        // known information are read now, before any member commits, as the
        // permanents all were before the event (CR 603.10a).
        let mut revealed_departures = Vec::new();
        let departing: Vec<_> = batch
            .events
            .iter()
            .map(|pending| match &pending.event {
                ProposedEvent::ZoneMove {
                    object_id,
                    from: Some(ZoneType::Stack),
                    to,
                    entry,
                } => {
                    // CR 708.9: a face-down spell that doesn't resolve onto
                    // the battlefield is revealed.
                    let reveals = !pending.suppressed
                        && *to != ZoneType::Battlefield
                        && (!to.is_public() || entry.is_face_down())
                        && self.state[*object_id].is_face_down()
                        && self.proposal_is_current(&pending.event);
                    if reveals {
                        revealed_departures.push(*object_id);
                    }
                    (None, reveals)
                }
                ProposedEvent::ZoneMove {
                    object_id,
                    from: Some(ZoneType::Battlefield),
                    to,
                    entry,
                } => {
                    let lki = self.snapshot_departing_permanent(*object_id);
                    // CR 708.9: reveal the physical card when the arrival
                    // itself won't show it. Replacements fixed the destination.
                    let reveals = !pending.suppressed
                        && (!to.is_public() || entry.is_face_down())
                        && lki.is_some()
                        && self.state[*object_id].is_face_down()
                        && self.proposal_is_current(&pending.event);
                    if reveals {
                        revealed_departures.push(*object_id);
                    }
                    (lki, reveals)
                }
                _ => (None, false),
            })
            .collect();
        // Count simultaneous reveals together before any card goes hidden.
        self.remember_revealed_decklists(&revealed_departures);
        let sources = if departing.iter().any(|(lki, _)| lki.is_some()) {
            self.snapshot_trigger_sources()
        } else {
            Vec::new()
        };
        // CR 603.10a: graveyard-departure triggers look back, including when
        // the source enters the battlefield from the graveyard in this batch.
        let departure_sources = if batch.events.iter().any(|pending| {
            matches!(
                pending.event,
                ProposedEvent::ZoneMove {
                    from: Some(ZoneType::Graveyard),
                    ..
                } | ProposedEvent::ZoneMove {
                    to: ZoneType::Exile,
                    ..
                }
            )
        }) {
            self.departure_sources()
        } else {
            Vec::new()
        };
        let mut results = Vec::with_capacity(batch.events.len());
        let mut followups = Vec::new();
        let mut died = Vec::new();
        let mut deaths = Vec::new();
        let mut destroyed = Vec::new();
        let mut shuffles = Vec::new();
        let mut fixed_arrivals = Vec::new();
        let shuffle_moved = matches!(batch.binding, EventBinding::Moved { shuffle: true, .. });
        let mut hits = Vec::new();
        let mut totals: Vec<(ObjectId, u32)> = Vec::new();
        let mut entering_blocks = Vec::new();
        // Each trigger's controller is the prevented permanent's controller
        // as its counters come off, read before this batch's deaths.
        let mut removed_this_way: Vec<(&ReplacedCounterRemoval, PlayerId, i32)> = Vec::new();
        let mut reflexive: Vec<ReflexiveTrigger> = Vec::new();
        let mut life_gains: Vec<(PlayerId, i32)> = Vec::new();
        let mut discards: [Vec<ObjectId>; 2] = Default::default();
        // Sacrifice is committed with this batch, after all replacement
        // choices. Match its subjects while every pre-batch permanent still
        // exists: moving a Food first would erase the predicate it satisfied.
        // Trigger placement still waits for the entire resolution to finish.
        if batch
            .events
            .iter()
            .any(|pending| pending.sacrifice.is_some())
        {
            let mut departed = std::collections::BTreeSet::new();
            let mut sacrifices = false;
            let exploiter = match batch.binding {
                EventBinding::Exploit { exploiter } => Some(exploiter),
                _ => None,
            };
            for pending in &batch.events {
                if !self.proposal_is_current(&pending.event) {
                    continue;
                }
                if let ProposedEvent::ZoneMove { object_id, .. } = &pending.event {
                    if !departed.insert(*object_id) {
                        continue;
                    }
                }
                if let Some((object_id, controller)) = pending.sacrifice {
                    super::turn::saturating_bump(
                        &mut self
                            .state
                            .record_player(controller, PlayerHistoryFact::PermanentsSacrificed)
                            .permanents_sacrificed,
                        1,
                    );
                    self.emit(GameEvent::PermanentSacrificed {
                        object_id,
                        controller,
                        exploiter,
                    });
                    sacrifices = true;
                }
            }
            if sacrifices {
                self.process_event_batch(&sources, &[]);
            }
        }
        // CR 702.72c: a permanent exiled by a champion ability is championed
        // by the ability's source, matched before it leaves the battlefield.
        if let EventBinding::Moved {
            linked: Some((champion, crate::state::ability::LinkedExile::Champion)),
            ..
        } = batch.binding
        {
            let controller = self
                .lookup_current_permanent(champion.creator)
                .ok()
                .and_then(|id| self.state.permanents[id].as_ref())
                .map(|permanent| permanent.controller);
            let mut championed = false;
            for pending in &batch.events {
                if let (
                    Some(controller),
                    ProposedEvent::ZoneMove {
                        object_id,
                        from: Some(ZoneType::Battlefield),
                        to: ZoneType::Exile,
                        ..
                    },
                ) = (controller, &pending.event)
                {
                    if self.proposal_is_current(&pending.event) {
                        self.emit(GameEvent::PermanentChampioned {
                            champion: champion.creator,
                            championed: *object_id,
                            controller,
                        });
                        championed = true;
                    }
                }
            }
            if championed {
                self.process_event_batch(&sources, &[]);
            }
        }
        // CR 704.8: deaths and opposing-counter removal are simultaneous.
        // Departure LKI and look-back sources still see both kinds of counters.
        if matches!(batch.binding, EventBinding::Deaths) {
            self.annihilate_opposing_counters();
        }
        // Heal removes damage marked before this batch, so simultaneous damage
        // from several sources at once still accumulates (CR 120.3).
        for pending in &batch.events {
            if let (Some(object), ProposedEvent::Damage { amount, .. }) =
                (pending.heal_prior, &pending.event)
            {
                if *amount > 0 && !pending.suppressed {
                    if let Some(id) = self.state.permanent_of(object) {
                        self.state.clear_damage(id);
                    }
                }
            }
        }
        for (pending, (departing_lki, reveals_departure)) in batch.events.iter().zip(departing) {
            let event = &pending.event;
            // "When damage is prevented this way" (CR 603.12).
            if let (Some(trigger), ProposedEvent::Damage { .. }) =
                (pending.reflexive.as_deref(), event)
            {
                reflexive.push(trigger.clone());
            }
            // The prevented damage is now zero and commits nothing; the
            // counters it removes instead come off with the batch.
            if let (
                Some(removal),
                ProposedEvent::Damage {
                    target: ProposedDamageTarget::Object(object),
                    ..
                }
                | ProposedEvent::ZoneMove {
                    object_id: object, ..
                }
                | ProposedEvent::Destroy { target: object, .. },
            ) = (&pending.counter_removal, event)
            {
                let removed = self.remove_counters_up_to(*object, removal.kind, removal.amount);
                if removal.heal {
                    if let Some(id) = self.state.permanent_of(*object) {
                        self.state.clear_damage(id);
                    }
                }
                let controller = self.source_controller(*object);
                if let (true, false, Some(controller)) =
                    (removed > 0, removal.then.is_empty(), controller)
                {
                    match removed_this_way.iter_mut().find(|(seen, ..)| {
                        seen.source == removal.source && seen.then == removal.then
                    }) {
                        Some((.., total)) => *total += removed,
                        None => removed_this_way.push((removal, controller, removed)),
                    }
                }
            }
            if let (Some(shield), ProposedEvent::Destroy { target, .. }) =
                (pending.regeneration, event)
            {
                self.regenerate(*target, shield);
            }
            if let (
                Some((kind, amount, by)),
                ProposedEvent::Damage {
                    target: ProposedDamageTarget::Object(object),
                    ..
                },
            ) = (pending.counter_gain, event)
            {
                if self.lookup_current_permanent(*object).is_ok() {
                    followups.push(ProposedEvent::CounterChange {
                        provenance: CounterProvenance::new(EventCause::Effect),
                        target: *object,
                        kind,
                        delta: amount,
                        by,
                    });
                }
            }
            if pending.suppressed {
                results.push(EventResult::default());
                continue;
            }
            let appearance = match event {
                ProposedEvent::ZoneMove {
                    object_id,
                    from,
                    to,
                    entry,
                } => match self.current_zone_move(*object_id, *from, *to, entry) {
                    Some(appearance) => Some(appearance),
                    None => {
                        results.push(EventResult::default());
                        continue;
                    }
                },
                _ if self.proposal_is_current(event) => None,
                _ => {
                    results.push(EventResult::default());
                    continue;
                }
            };
            let death = match (&batch.binding, event) {
                (
                    EventBinding::Deaths,
                    ProposedEvent::ZoneMove {
                        object_id,
                        to: ZoneType::Graveyard,
                        ..
                    },
                ) => self.object_event_ref(*object_id),
                _ => None,
            };
            let destroyed_ref = match (&batch.binding, event) {
                (
                    EventBinding::Destroyed,
                    ProposedEvent::ZoneMove {
                        object_id,
                        from: Some(ZoneType::Battlefield),
                        to: ZoneType::Graveyard,
                        ..
                    },
                ) if self.presentation.is_some() => self.object_event_ref(*object_id),
                _ => None,
            };
            let mut shown_printing = None;
            if let ProposedEvent::ZoneMove {
                object_id,
                from,
                to,
                entry,
            } = event
            {
                let card = self.state.entry_object(*object_id);
                let owner = card.owner;
                let revealed_to_hand =
                    matches!(batch.binding, EventBinding::Moved { reveal: true, .. })
                        && *to == ZoneType::Hand
                        && matches!(from, Some(ZoneType::Library | ZoneType::Graveyard) | None);
                // Outside-game cards are revealed by their caller. A library
                // card may already be public for this instruction (CR 701.20a).
                let reveal_from_library = revealed_to_hand
                    && *from == Some(ZoneType::Library)
                    && !self.library_position_is_public(*object_id)
                    && !self.was_revealed_in_library(owner, *object_id);
                let reveal = (reveal_from_library
                    || reveals_departure
                    || entry.shuffle_library == Some(true))
                .then(|| card.retained_base().0)
                .and_then(CardDefId::catalog_id);
                shown_printing = if reveals_departure {
                    reveal
                } else {
                    revealed_to_hand.then_some(card.definition_id)
                };
                if reveal_from_library {
                    self.remember_decklist(owner, &[*object_id]);
                }
                if let Some(reveal_before_shuffle) = entry.shuffle_library {
                    let revealed_in_library = reveal_before_shuffle
                        && *from == Some(ZoneType::Library)
                        && *to == ZoneType::Library;
                    if reveal_before_shuffle && !reveals_departure {
                        let revealed: Vec<_> = shuffles
                            .iter()
                            .filter(|(seat, _)| *seat == owner)
                            .filter_map(|(_, object)| *object)
                            .chain(std::iter::once(*object_id))
                            .collect();
                        self.remember_decklist(owner, &revealed);
                    }
                    shuffles.push((owner, revealed_in_library.then_some(*object_id)));
                } else if shuffle_moved {
                    // The shuffle survives a replacement that sends the object
                    // to a different zone (CR 701.24c).
                    if !shuffles.iter().any(|(seat, _)| *seat == owner) {
                        shuffles.push((owner, None));
                    }
                }
                if let Some(definition) = reveal {
                    self.emit(GameEvent::CardRevealed { owner, definition });
                }
            }
            let discarding = match event {
                ProposedEvent::ZoneMove {
                    object_id, entry, ..
                } if entry.discard.is_some() => Some(self.state.entry_object(*object_id).owner),
                _ => None,
            };
            let departure_controller = departing_lki.as_ref().map(|lki| lki.controller);
            if let Some(sink) = self.presentation.as_deref_mut() {
                sink.milling = matches!(batch.binding, EventBinding::Milled);
            }
            let mut result = self.commit_proposed_event(
                event,
                appearance,
                shown_printing,
                departing_lki,
                &mut followups,
            );
            if let Some(sink) = self.presentation.as_deref_mut() {
                sink.milling = false;
            }
            if let Some((departed, controller)) = result.departed().zip(departure_controller) {
                // CR 700.4: a battlefield object dies if it arrives in a graveyard.
                if let Some(arrival) = result
                    .arrivals()
                    .find(|&arrival| self.state.zones.zone_of(arrival) == Some(ZoneType::Graveyard))
                {
                    deaths.push(crate::flow::event::Death {
                        arrival,
                        departed: departed.id(),
                        controller,
                    });
                }
            }
            if let Some(second_first) = pending.second_card_first {
                self.order_meld_arrivals(&mut result, second_first, &batch.binding);
            }
            if result.committed {
                if let ProposedEvent::ZoneMove {
                    to: ZoneType::Battlefield,
                    entry,
                    ..
                } = event
                {
                    entering_blocks.extend(entry.blocked_attacker.zip(result.arrivals().next()));
                }
                // "When you do" fires only if the replaced move happened. An
                // entry copy's trigger belongs to the permanent that arrived
                // on the battlefield, not the spell it replaced.
                if let Some(trigger) = pending.reflexive.as_deref() {
                    if trigger.context.is_some() {
                        let arrived = result.arrivals().find(|&object| {
                            self.state.zones.zone_of(object) == Some(ZoneType::Battlefield)
                        });
                        if let Some(object) = arrived {
                            reflexive.push(ReflexiveTrigger {
                                source: object,
                                ..trigger.clone()
                            });
                        }
                    } else if result
                        .arrivals()
                        .any(|object| self.state.zones.zone_of(object) == Some(ZoneType::Exile))
                    {
                        reflexive.push(trigger.clone());
                    }
                }
                if let Some(link) = pending.exile_link.as_ref() {
                    for object in result.arrivals() {
                        if self.state.zones.zone_of(object) != Some(ZoneType::Exile) {
                            continue;
                        }
                        if link.linked {
                            let ability_set = self.linked_to_printed(link.source).set;
                            self.state
                                .link_exile(link.source, ability_set, object, None);
                        }
                        if link.gain_life > 0 {
                            life_gains.push((link.controller, link.gain_life));
                        }
                    }
                }
                if let Some(player) = discarding {
                    discards[player.0].extend(result.arrivals());
                }
                let explicit_end = match event {
                    ProposedEvent::ZoneMove {
                        to: ZoneType::Library,
                        entry,
                        ..
                    } => entry.library_end,
                    _ => None,
                };
                let end = explicit_end.or(match batch.binding {
                    EventBinding::Moved { library_end, .. } => library_end,
                    _ => None,
                });
                if let Some(end) = end.filter(|end| *end != LibraryEnd::Top) {
                    self.place_library_arrivals(&result, end);
                }
                if let Some(end) = end {
                    fixed_arrivals.extend(result.arrivals().filter_map(|object| {
                        (self.state.zones.zone_of(object) == Some(ZoneType::Library))
                            .then_some((object, end))
                    }));
                }
                died.extend(death);
                destroyed.extend(destroyed_ref);
                if matches!(batch.binding, EventBinding::Combat) {
                    hits.extend(result.combat_hit);
                    if let Some((source, amount)) = result.combat_damage {
                        match totals.iter_mut().find(|(dealer, _)| *dealer == source) {
                            Some((_, total)) => *total += amount,
                            None => totals.push((source, amount)),
                        }
                    }
                }
            }
            results.push(result);
        }
        // Cards put on the bottom "in a random order" are shuffled there
        // together once every arrival has been placed (CR 401.4).
        let random_bottoms = self.by_library_owner(
            fixed_arrivals
                .iter()
                .filter(|(_, end)| *end == LibraryEnd::BottomRandom)
                .map(|&(object, _)| object),
        );
        // Keep only the positions and knowledge that survive the shuffle
        // (CR 701.24g). Use the order already chosen for melded arrivals.
        let mut fixed_positions: Vec<_> = fixed_arrivals
            .into_iter()
            .filter_map(|(object, end)| {
                let owner = self.state[object].owner;
                if !shuffles.iter().any(|(seat, _)| *seat == owner) {
                    return None;
                }
                let position = self.library_from_top(owner).position(|id| id == object)?;
                let knowledge = &self.state.players[owner.0].known_library;
                Some((
                    object,
                    owner,
                    end,
                    position,
                    knowledge.public.contains_key(&position),
                    knowledge.own.contains_key(&position),
                ))
            })
            .collect();
        fixed_positions.sort_by_key(|&(_, _, end, position, _, _)| match end {
            LibraryEnd::Top => usize::MAX - position,
            LibraryEnd::Bottom | LibraryEnd::BottomRandom | LibraryEnd::FromTop(_) => position,
        });
        // All simultaneous moves have used the pre-shuffle ordering. Include
        // the replacement's same-zone reveals in the shuffle's retirement.
        for (owner, revealed) in shuffles {
            if let Some(object) = revealed {
                self.reveal_in_library(&[object]);
            }
            self.shuffle_library(owner);
        }
        for &(object, owner, end, _, _, _) in &fixed_positions {
            let index = self.library_index(owner, end, 1);
            self.place_library_arrival(owner, object, index);
        }
        for (object, owner, _, _, public, own) in fixed_positions {
            if public {
                self.reveal_library_objects(owner, &[object]);
            }
            if own {
                self.remember_library_objects(owner, &[object]);
            }
        }
        for (owner, mut objects) in random_bottoms {
            objects.retain(|object| self.state.zones.zone_of(*object) == Some(ZoneType::Library));
            self.place_library_order(owner, &mut objects, LibraryEnd::BottomRandom);
        }
        // Derive control once all simultaneous moves are visible. An Aura
        // departing with its host cannot transfer the departing host back.
        self.refresh_control();
        // All entrants and departures are visible before deciding which creatures
        // entered blocking, and before any entry or block triggers are matched.
        if !entering_blocks.is_empty() {
            self.record_entering_blockers(entering_blocks);
        }

        self.link_entry_exiles(batch, &results);
        self.record_created_tokens(batch, &results);
        if let EventBinding::Moved {
            linked: Some((linked_source, linked_exile)),
            ..
        } = batch.binding
        {
            let returns = linked_exile == crate::state::ability::LinkedExile::UntilSourceLeaves;
            for (pending, result) in batch.events.iter().zip(&results) {
                let origin = match &pending.event {
                    ProposedEvent::ZoneMove { from, .. } => *from,
                    _ => None,
                };
                let return_to = returns.then_some(origin.unwrap_or(ZoneType::Battlefield));
                for object in result.arrivals() {
                    if self.state.zones.zone_of(object) != Some(ZoneType::Exile) {
                        continue;
                    }
                    match return_to {
                        Some(zone)
                            if self
                                .lookup_current_permanent(linked_source.creator)
                                .is_err() =>
                        {
                            followups.push(self.zone_move_proposal(
                                object,
                                zone,
                                ZoneEntry::default(),
                            ));
                        }
                        _ => self.state.link_exile(
                            linked_source.creator,
                            linked_source.set,
                            object,
                            return_to,
                        ),
                    }
                }
            }
        }
        // One "when one or more counters are removed this way" trigger per
        // source for the whole simultaneous event, X the counters removed.
        for (removal, controller, removed) in removed_this_way {
            self.enqueue_inline_trigger(
                AbilitySource::exact(removal.source),
                controller,
                InlineTrigger::new(TriggerCarrier::Reflexive, removal.then.clone()),
                None,
            )
            .x = removed;
        }
        for (player, amount) in life_gains {
            self.change_life(player, amount);
        }
        for trigger in reflexive {
            let pending = self.enqueue_inline_trigger(
                AbilitySource::exact(trigger.source),
                trigger.controller,
                InlineTrigger::new(TriggerCarrier::Reflexive, trigger.effects),
                trigger.context,
            );
            pending.player = trigger.player;
            pending.triggering_amount = trigger.amount;
        }
        if !died.is_empty() {
            self.emit_observation_event(GameEvent::PermanentsDied { objects: died });
        }
        if !deaths.is_empty() {
            self.emit_trigger_event(GameEvent::DeathBatch { deaths });
        }
        if !destroyed.is_empty() {
            self.presentation_destroyed(&destroyed);
        }
        if !hits.is_empty() {
            self.emit(GameEvent::CombatDamageToPlayers { hits });
        }
        if !totals.is_empty() {
            self.emit_trigger_event(GameEvent::CombatDamageTotals { dealt: totals });
        }
        for (seat, cards) in discards
            .into_iter()
            .enumerate()
            .filter(|(_, cards)| !cards.is_empty())
        {
            super::turn::saturating_bump(
                &mut self
                    .state
                    .record_player(PlayerId(seat), PlayerHistoryFact::CardsDiscarded)
                    .cards_discarded,
                cards.len() as u16,
            );
            self.emit_trigger_event(GameEvent::CardsDiscarded {
                player: PlayerId(seat),
                cards,
            });
        }
        self.process_event_batch(&sources, &departure_sources);
        self.settle_event_boundary();
        BatchProgress::Complete { results, followups }
    }

    /// CR 101.4c: a look belongs to the selected entry instruction.
    pub(crate) fn begin_member_question(
        &mut self,
        batch: &mut EventBatch,
        q: MemberQuestion,
    ) -> Decision {
        batch.cursor = q.member;
        if matches!(&q.decision, Decision::Payment(p) | Decision::Behold(p) if p.entry.is_some()) {
            batch.events[q.member].entry_payment = None;
        }
        if q.look_at_opponent_hand {
            self.remember_hand(self.next_player(q.decision.player()));
        }
        q.decision
    }

    fn entry_question(
        &self,
        member: usize,
        entering: &ProspectiveEntry<'_>,
        pending: &PendingEvent,
        taken: &[ObjectId],
    ) -> Option<MemberQuestion> {
        let (object, entry) = (entering.object, entering.entry);
        let player = self.entry_controller(object, entry);
        if let Some(cost) = &pending.entry_payment {
            let mut progress = super::payment::PaymentProgress::new(
                player,
                super::payment::CostComponent::resolving(cost),
                Vec::new(),
                Vec::new(),
            );
            progress.entry = Some(object);
            return Some(MemberQuestion {
                member,
                object: Some(object),
                decision: progress.decision(),
                look_at_opponent_hand: false,
            });
        }
        if pending.entry_moved.is_none() {
            if let Some(decision) = self.entry_move_choice(entering, taken) {
                return Some(MemberQuestion {
                    member,
                    object: Some(object),
                    decision,
                    look_at_opponent_hand: false,
                });
            }
        }
        if entry.chosen.is_some() {
            return None;
        }
        let (kind, look_at_opponent_hand) =
            self.own_entry_replacements(entering)
                .iter()
                .find_map(|effect| match effect {
                    ReplacementEffect::AsEntersChoose {
                        kind,
                        look_at_opponent_hand,
                    } => Some((kind.clone(), *look_at_opponent_hand)),
                    _ => None,
                })?;
        Some(MemberQuestion {
            member,
            object: Some(object),
            decision: EntryQuestion {
                object: Some(object),
                kind,
            }
            .decision(self, player),
            look_at_opponent_hand,
        })
    }

    /// The entry's own `AsEntersMove`.
    fn entry_move_replacement(
        &self,
        entering: &ProspectiveEntry<'_>,
    ) -> Option<(
        &ObjectClause,
        How,
        Option<&EffectValue>,
        Option<(CounterKind, u8)>,
    )> {
        self.own_entry_replacements(entering)
            .iter()
            .find_map(|effect| match effect {
                ReplacementEffect::AsEntersMove {
                    what,
                    how,
                    max,
                    counters_per_object,
                } => Some((what, *how, max.as_ref(), *counters_per_object)),
                _ => None,
            })
    }

    /// `AsEntersMove`: pick any number of objects, up to `max`. X is the
    /// entering spell's, so 0 if it was not cast. `taken` are objects other
    /// entrants of this event already chose to give up.
    fn entry_move_choice(
        &self,
        entering: &ProspectiveEntry<'_>,
        taken: &[ObjectId],
    ) -> Option<Decision> {
        let (object, entry) = (entering.object, entering.entry);
        let (what, how, max, _) = self.entry_move_replacement(entering)?;
        let player = self.entry_controller(object, entry);
        let frame = entry.replacement_frame(player, object);
        let max = max.map(|max| {
            self.effect_value_in(max, &frame, None, Asker::Frame(&frame))
                .max(0) as usize
        });
        let candidates: Vec<_> = self
            .entry_clause_objects(what, player, object)
            .into_iter()
            .filter_map(|target| self.target_object(target))
            .filter(|candidate| !taken.contains(candidate))
            .collect();
        let max = max.map_or(candidates.len(), |max| max.min(candidates.len()));
        (max > 0).then(|| Decision::SelectObjects {
            origin: super::decision::SelectionOrigin::AsEnters(how),
            player,
            from: None,
            pool: candidates.clone(),
            look: None,
            candidates,
            selected: Vec::new(),
            max_total_mana_value: None,
            slots: None,
            min: 0,
            max,
            may: false,
            distinct_names: false,
            effects: Vec::new(),
            if_declined: Vec::new(),
            walk: None,
        })
    }

    /// The chosen objects leave in the same batch as the entry, which already
    /// carries their counters (CR 614.12a).
    pub(crate) fn choose_entry_move(
        &mut self,
        batch: &mut EventBatch,
        how: How,
        chosen: Vec<ObjectId>,
    ) {
        let member = batch.cursor;
        let counters = ProspectiveEntry::of(self, &batch.events[member].event)
            .and_then(|entering| self.entry_move_replacement(&entering)?.3);
        let pending = &mut batch.events[member];
        if let (Some((kind, each)), ProposedEvent::ZoneMove { entry, .. }) =
            (counters, &mut pending.event)
        {
            entry
                .counters
                .change(kind, i32::from(each) * chosen.len() as i32);
        }
        pending.entry_moved = Some(chosen.clone());
        let ordinal = pending.ordinal;
        for object in chosen {
            let event = match how {
                How::Sacrificed => ProposedEvent::Sacrifice { target: object },
                _ => self.zone_move_proposal(object, ZoneType::Exile, ZoneEntry::default()),
            };
            batch.events.extend(self.pending_event(ordinal, event));
        }
    }

    /// CR 607.2a: link what an entry exiled to the permanent that arrived.
    fn link_entry_exiles(&mut self, batch: &EventBatch, results: &[EventResult]) {
        for (entering, arrival) in batch.events.iter().zip(results) {
            let Some(cards) = &entering.entry_moved else {
                continue;
            };
            let Some(source) = arrival
                .arrivals()
                .find(|&object| self.state.zones.zone_of(object) == Some(ZoneType::Battlefield))
            else {
                continue;
            };
            let ability_set = self.linked_to_printed(source).set;
            for (pending, result) in batch.events.iter().zip(results) {
                if !matches!(&pending.event, ProposedEvent::ZoneMove { object_id, .. } if cards.contains(object_id))
                {
                    continue;
                }
                for object in result.arrivals() {
                    if self.state.zones.zone_of(object) == Some(ZoneType::Exile) {
                        self.state.link_exile(source, ability_set, object, None);
                    }
                }
            }
        }
    }

    /// CR 111.2: count each token that arrived from nowhere for its creator.
    /// Read at commit, so every member of one event is still "the first time".
    fn record_created_tokens(&mut self, batch: &EventBatch, results: &[EventResult]) {
        for (pending, result) in batch.events.iter().zip(results) {
            let ProposedEvent::ZoneMove {
                from: None, entry, ..
            } = &pending.event
            else {
                continue;
            };
            for object in result.arrivals() {
                if self.state.zones.zone_of(object) != Some(ZoneType::Battlefield)
                    || self.state[object].kind() != ObjectKind::Token
                {
                    continue;
                }
                let controller = self.entry_controller(object, entry);
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(controller, PlayerHistoryFact::TokensCreated)
                        .tokens_created,
                    1,
                );
            }
        }
    }

    /// CR 508.4: a creation may already specify attacking before its
    /// individual entrants have chosen defenders.
    pub(crate) fn tokens_enter_attacking(
        &self,
        binding: &EventBinding,
        controller: PlayerId,
        entry: &ZoneEntry,
    ) -> bool {
        entry.attack_target.is_some()
            || (matches!(binding, EventBinding::Created { attacking: true })
                && self.state.combat.is_some()
                && controller == self.active_player())
    }

    /// The physical tokens of a creation whose replacements have finished,
    /// allocated outside every zone, as entry proposals under its terms.
    fn allocate_tokens(
        &mut self,
        definition: &TokenSource,
        controller: PlayerId,
        count: i32,
        entry: &ZoneEntry,
    ) -> Vec<ProposedEvent> {
        let mut entries = Vec::new();
        for _ in 0..count {
            let object = match definition {
                TokenSource::Registered { key, base_pt } => {
                    self.prepare_token(key, controller, *base_pt)
                }
                TokenSource::Copy { values, exceptions } => {
                    Some(self.prepare_token_copy(values, controller, exceptions))
                }
            };
            if let Some(object) = object {
                entries.push(self.zone_move_proposal(object, ZoneType::Battlefield, entry.clone()));
            }
        }
        entries
    }

    fn entry_controller(&self, object: ObjectId, entry: &ZoneEntry) -> PlayerId {
        entry
            .controller
            .unwrap_or(self.state.entry_object(object).owner)
    }

    /// CR 508.4: a permanent put onto the battlefield attacking (a created
    /// token or a moved card) chooses its defender as it enters when multiple
    /// defenders are legal, and takes the sole defender otherwise. Returns the
    /// choosing player and the legal defenders of an entry still to choose.
    fn attacking_entry_defenders(
        &self,
        binding: &EventBinding,
        entering: &ProspectiveEntry<'_>,
    ) -> Option<(PlayerId, Vec<super::combat::AttackTarget>)> {
        let only = match binding {
            _ if entering.entry.enters_attacking => None,
            EventBinding::Created { attacking: true } => None,
            EventBinding::Moved {
                attacking: Some(AttackingDestination::AnyDefender),
                ..
            } => None,
            EventBinding::Moved {
                attacking: Some(AttackingDestination::Player(player)),
                ..
            } => Some(*player),
            _ => return None,
        };
        if entering.entry.attack_target.is_some() || self.state.combat.is_none() {
            return None;
        }
        // Only a creature enters attacking (CR 506.3, 508.4); a noncreature
        // is never asked what it attacks.
        if !entering.arrives_as_creature() {
            return None;
        }
        let player = self.entry_controller(entering.object, entering.entry);
        if player != self.active_player() {
            return None;
        }
        // CR 508.4: an effect naming the player attacks that player and
        // never a planeswalker or battle; if they are not defending, the
        // entrant is simply not attacking.
        let defenders = self.attack_targets(player).filter(|target| {
            only.is_none_or(|only| *target == super::combat::AttackTarget::Player(only))
        });
        let defenders: Vec<_> = defenders.collect();
        (!defenders.is_empty()).then_some((player, defenders))
    }

    /// CR 303.4f–g: an Aura put onto the battlefield without a specified
    /// attachment chooses among the legal permanents or players as it
    /// enters. It isn't cast, so hexproof and shroud don't apply; protection
    /// does (CR 303.4d, 702.16c).
    fn enter_attached_choice(&self, pending: &mut PendingEvent) -> Option<Decision> {
        let ProposedEvent::ZoneMove {
            object_id,
            to: ZoneType::Battlefield,
            ref entry,
            ..
        } = pending.event
        else {
            return None;
        };
        let face = self.battlefield_entry_face(object_id, entry)?;
        if !face.has_subtype("Aura") {
            return None;
        }
        let player = self.entry_controller(object_id, entry);
        let enchant = face.enchant().filter(|_| !face.types.is_creature());
        let aura = self.face_targeting_source(player, face);
        let can_enchant = |id: PermanentId, spec: &crate::state::ability::TargetSpec| {
            spec.permanent_clause().is_some_and(|clause| {
                self.permanent_matches_clause(id, clause, player, Asker::Source(object_id))
                    && !self.protected_from(id, &aura)
            })
        };
        if let Some(attachment) = entry.attached_to {
            // CR 303.4g: an Aura that can't enchant the stated object or
            // player stays where it is.
            let legal = enchant.is_some_and(|spec| match attachment.player() {
                Some(seat) => self.can_enchant_player(seat, spec, &aura),
                None => attachment
                    .object()
                    .and_then(|host| self.lookup_current_permanent(host).ok())
                    .is_some_and(|id| can_enchant(id, spec)),
            });
            if !legal {
                pending.suppressed = true;
            }
            return None;
        }
        let mut candidates = Vec::new();
        if let Some(spec) = enchant {
            let seats = [self.active_player(), self.non_active_player()];
            candidates.extend(
                seats
                    .into_iter()
                    .filter(|&seat| self.can_enchant_player(seat, spec, &aura))
                    .map(Target::Player),
            );
            candidates.extend(
                seats
                    .into_iter()
                    .flat_map(|seat| self.iter_battlefield_permanents(seat))
                    .filter(|&id| can_enchant(id, spec))
                    .map(Target::Permanent),
            );
        }
        if candidates.is_empty() {
            pending.suppressed = true;
            return None;
        }
        Some(Decision::AttachOnEntry {
            player,
            aura: object_id,
            candidates,
        })
    }

    /// CR 616.1c: copy replacements take priority over other entry terms.
    /// An own replacement may ask which permanent to copy once selected.
    fn entry_copy_choices<'a>(
        &self,
        pending: &PendingEvent,
        candidates: &'a [ReplacementCandidate],
    ) -> Vec<(&'a ReplacementCandidate, Option<Vec<Target>>)> {
        let ProposedEvent::ZoneMove {
            object_id,
            to: ZoneType::Battlefield,
            entry,
            ..
        } = &pending.event
        else {
            return Vec::new();
        };
        candidates
            .iter()
            .filter(|candidate| {
                pending
                    .selected_copy
                    .is_none_or(|id| id == candidate.identity)
            })
            .filter_map(|candidate| match candidate.effect.declared()? {
                ReplacementEffect::EntersAsCopy {
                    on: EntryCopyScope::This(clause),
                    ..
                } => {
                    let player = self.entry_controller(*object_id, entry);
                    let models = self.entry_clause_objects(clause, player, *object_id);
                    (!models.is_empty()).then_some((candidate, Some(models)))
                }
                ReplacementEffect::EntersAsCopy {
                    on: EntryCopyScope::Matching { .. },
                    ..
                } => Some((candidate, None)),
                _ => None,
            })
            .collect()
    }

    /// A decline spends the offered replacement and preserves the current copy.
    pub(crate) fn choose_entry_copy(
        &mut self,
        batch: &mut EventBatch,
        replacement_index: usize,
        of: Option<Target>,
    ) {
        let pending = &mut batch.events[batch.cursor];
        pending.selected_copy = None;
        let ProposedEvent::ZoneMove {
            object_id, entry, ..
        } = &pending.event
        else {
            unreachable!("entry copy decision belongs to a zone move");
        };
        pending
            .applied
            .push(self.own_entry_copy_id(*object_id, replacement_index));
        let Some(of) = of else { return };
        let source = self.target_object(of).expect("offered model");
        let ReplacementEffect::EntersAsCopy {
            tapped,
            exceptions,
            additional_counters,
            copied_counters,
            then,
            ..
        } = self
            .battlefield_entry_face(*object_id, entry)
            .expect("offered entry has a permanent face")
            .replacement_effects[replacement_index]
            .clone()
        else {
            unreachable!("entry copy decision binds its replacement");
        };
        if !then.is_empty() && matches!(of, Target::GraveyardCard(_)) {
            pending.reflexive = Some(Box::new(ReflexiveTrigger {
                source: *object_id,
                controller: self.entry_controller(*object_id, entry),
                effects: then,
                context: Some(of),
                player: None,
                amount: 0,
            }));
        }
        self.apply_entry_copy(
            pending,
            source,
            tapped,
            &exceptions,
            additional_counters.as_ref(),
            copied_counters,
        );
    }

    /// Objects an as-enters instruction may name: battlefield permanents, and
    /// cards in the graveyards the clause names (CR 614.12a, 707.5), never the
    /// entering card itself.
    fn entry_clause_objects(
        &self,
        clause: &crate::state::ability::ObjectClause,
        player: PlayerId,
        entering: ObjectId,
    ) -> Vec<Target> {
        let mut models: Vec<Target> = self
            .clause_permanents(clause, player, Asker::Source(entering))
            .into_iter()
            .map(Target::Permanent)
            .collect();
        if clause.accepts_zone(ZoneType::Graveyard) {
            for seat in [PlayerId(0), PlayerId(1)] {
                for &card in self
                    .state
                    .zones
                    .zone_objects(ZoneType::Graveyard, seat)
                    .iter()
                {
                    if card != entering
                        && clause.branches_in(ZoneType::Graveyard).any(|branch| {
                            branch.whose.matches(player, seat, || Some(seat))
                                && self.object_matches_predicate(
                                    card,
                                    &branch.predicate,
                                    Asker::Source(entering),
                                )
                        })
                    {
                        models.push(Target::GraveyardCard(card));
                    }
                }
            }
        }
        models
    }

    fn own_entry_copy_id(&self, object: ObjectId, index: usize) -> ReplacementId {
        ReplacementId {
            source: object,
            definition_index: index,
            static_ability: false,
            effect: None,
            copy_definition: Some(self.state.entry_object(object).definition_id),
        }
    }

    fn apply_entry_copy(
        &mut self,
        pending: &mut PendingEvent,
        source: ObjectId,
        tapped: bool,
        exceptions: &[crate::state::effect::CopyException],
        additional_counters: Option<&(CounterKind, EffectValue)>,
        copied_counters: bool,
    ) {
        let ProposedEvent::ZoneMove {
            object_id: object,
            entry,
            ..
        } = &mut pending.event
        else {
            unreachable!("copy replacement belongs to a zone move");
        };
        let pack = default_content_pack();
        // CR 122.6, 707.9e: the copied permanent's counters as they are now.
        let copied: Vec<(CounterKind, i32)> = if copied_counters {
            self.state
                .permanent_of(source)
                .and_then(|id| self.state.permanents[id].as_ref())
                .map(|permanent| {
                    CounterKind::ALL
                        .into_iter()
                        .map(|kind| (kind, permanent.counter_count(kind)))
                        .filter(|&(_, count)| count > 0)
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let source = self.copiable_values(source);
        let mut faces = pack.transforming_faces(self.state.entry_object(*object));
        if let Some(faces) = faces.as_mut() {
            if matches!(entry.face, EntryFace::Transformed | EntryFace::ModalBack) {
                faces.back_up = true;
            }
        }
        self.state
            .entry_object_mut(*object)
            .become_copy_of_values(source, faces, exceptions);
        if !matches!(entry.face, EntryFace::FaceDown | EntryFace::Melded { .. }) {
            entry.face = EntryFace::Front;
        }
        entry.entry_copy = true;
        entry.tapped |= tapped;
        // CR 707.9e: a later copy supersedes the earlier copy's extra counters.
        let mut counters: Vec<(CounterKind, i32)> = copied;
        counters.extend(additional_counters.and_then(|(kind, value)| {
            let frame = entry.replacement_frame(self.entry_controller(*object, entry), *object);
            let asker = entry
                .chosen
                .as_ref()
                .map_or(Asker::Frame(&frame), |chosen| {
                    Asker::Entering(*object, chosen)
                });
            let count = self.effect_value_in(value, &frame, None, asker);
            (count > 0).then_some((*kind, count))
        }));
        pending.copy_counters = (!counters.is_empty()).then(|| counters.into_boxed_slice());
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn entry_copy_replacement(
        &self,
        event: &ProposedEvent,
        index: usize,
    ) -> Option<&ReplacementEffect> {
        let entering = ProspectiveEntry::of(self, event)?;
        self.own_entry_replacements(&entering).get(index)
    }

    /// Own replacements of the face that would enter, as it would exist on
    /// the battlefield (CR 614.12): a static ability that removes its
    /// abilities (an ability loss, or a basic land type, CR 305.7), or the
    /// effect putting it there (CR 611.2e), leaves it none. Other permanents
    /// can still replace the same entry.
    fn own_entry_replacements(&self, entering: &ProspectiveEntry<'_>) -> &[ReplacementEffect] {
        let Some(face) = self.battlefield_entry_face(entering.object, entering.entry) else {
            return &[];
        };
        if !face.replacement_effects.is_empty()
            && (self.layer_board().removes_abilities
                || !face.statics.is_empty()
                || entering.entry.entry_modifications.is_some())
            && entering
                .replacement_view()
                .is_some_and(|(_, view)| view.printed_replacements(face).is_empty())
        {
            return &[];
        }
        &face.replacement_effects
    }

    pub(crate) fn choose_replacement(
        &mut self,
        batch: &mut EventBatch,
        candidate: &ReplacementCandidate,
    ) {
        let pending = &mut batch.events[batch.cursor];
        if matches!(
            candidate.effect,
            CandidateEffect::Declared(ReplacementEffect::EntersAsCopy {
                on: EntryCopyScope::This(_),
                ..
            })
        ) {
            pending.selected_copy = Some(candidate.identity);
        } else {
            self.apply_replacement(pending, candidate);
        }
    }

    /// "You may": the offered replacement is spent without applying (CR 614.5).
    pub(crate) fn decline_replacement(
        &mut self,
        batch: &mut EventBatch,
        candidates: &[ReplacementCandidate],
    ) {
        let declined = candidates.iter().find(|candidate| candidate.is_optional());
        batch.events[batch.cursor]
            .applied
            .extend(declined.map(|candidate| candidate.identity));
    }

    fn affected_player(&self, event: &ProposedEvent) -> PlayerId {
        match event {
            ProposedEvent::Damage { target, .. } => self
                .damage_target_controller(*target)
                .expect("current target"),
            ProposedEvent::CreateTokens { controller, .. } => *controller,
            ProposedEvent::LifeChange { player, .. }
            | ProposedEvent::PlayerCounterChange { player, .. }
            | ProposedEvent::Draw { player, .. }
            | ProposedEvent::Mill { player, .. } => *player,
            ProposedEvent::Connive { controller, .. } => *controller,
            ProposedEvent::Destroy { target, .. }
            | ProposedEvent::Sacrifice { target }
            | ProposedEvent::CounterChange { target, .. } => {
                let id = self
                    .lookup_current_permanent(*target)
                    .expect("current object");
                self.state.permanents[id]
                    .as_ref()
                    .expect("permanent")
                    .controller
            }
            ProposedEvent::ZoneMove {
                object_id: object,
                to: ZoneType::Battlefield,
                entry,
                ..
            } => self.entry_controller(*object, entry),
            ProposedEvent::ZoneMove {
                object_id: object, ..
            } => self
                .state
                .permanent_of(*object)
                .and_then(|id| self.state.permanents[id].as_ref().map(|p| p.controller))
                .or_else(|| self.spell_on_stack(*object).map(|s| s.controller))
                .unwrap_or_else(|| self.state.entry_object(*object).owner),
        }
    }

    /// Execute an event whose caller requires an immediate result. Game
    /// operations that can ask a replacement question retain an EventBatch on
    /// their EffectFrame; this entry point must never turn Pending into success.
    pub(crate) fn apply_immediate_event(&mut self, event: ProposedEvent) -> bool {
        let batch = self.event_batch(EventBinding::None, [event]);
        self.complete_immediate_batch(batch)
            .first()
            .is_some_and(|result| result.committed)
    }

    /// Commit `batch` and every consequence of it without a retained caller,
    /// returning the root's results.
    /// An optional entry copy is declined: no caller can ask for it.
    pub(crate) fn complete_immediate_batch(&mut self, mut batch: EventBatch) -> Vec<EventResult> {
        let (results, mut followups) = self.advance_immediate_batch(&mut batch);
        while !followups.is_empty() {
            let mut next = self.event_batch(EventBinding::None, followups);
            followups = self.advance_immediate_batch(&mut next).1;
        }
        results
    }

    fn advance_immediate_batch(
        &mut self,
        batch: &mut EventBatch,
    ) -> (Vec<EventResult>, Vec<ProposedEvent>) {
        loop {
            match self.advance_event_batch(batch, None) {
                BatchProgress::Complete { results, followups } => return (results, followups),
                BatchProgress::Decision(decision) => match *decision {
                    Decision::EnterAsCopy {
                        replacement_index, ..
                    } => self.choose_entry_copy(batch, replacement_index, None),
                    Decision::OrderReplacement { candidates, .. }
                        if candidates.iter().any(ReplacementCandidate::is_optional) =>
                    {
                        self.decline_replacement(batch, &candidates)
                    }
                    _ => panic!("event requiring a choice needs a retained caller"),
                },
            }
        }
    }

    fn proposal_is_current(&self, event: &ProposedEvent) -> bool {
        match event {
            ProposedEvent::Damage {
                source,
                target,
                amount,
                ..
            } => {
                *amount > 0
                    && source.is_none_or(|source| self.damage_source_is_known(source))
                    && match target {
                        ProposedDamageTarget::Player(player) => {
                            self.state.players.get(player.0).is_some()
                        }
                        ProposedDamageTarget::Object(object) => {
                            self.lookup_current_permanent(*object).is_ok()
                        }
                    }
            }
            ProposedEvent::CreateTokens {
                controller, count, ..
            } => *count > 0 && self.state.players.get(controller.0).is_some(),
            ProposedEvent::PlayerCounterChange { player, delta, .. }
            | ProposedEvent::LifeChange { player, delta, .. } => {
                *delta != 0 && self.state.players.get(player.0).is_some()
            }
            ProposedEvent::Destroy { target, .. } => self.lookup_current_permanent(*target).is_ok(),
            // CR 101.2: a permanent that can't be sacrificed stays.
            ProposedEvent::Sacrifice { target } => self
                .lookup_current_permanent(*target)
                .is_ok_and(|id| self.can_be_sacrificed(id)),
            // CR 614.17c: a prohibited placement never happens, so nothing
            // is offered the chance to replace it.
            ProposedEvent::CounterChange { target, delta, .. } => self
                .lookup_current_permanent(*target)
                .is_ok_and(|id| *delta <= 0 || self.can_have_counters_put_on(id)),
            ProposedEvent::ZoneMove {
                object_id,
                from,
                to,
                entry,
            } => self
                .current_zone_move(*object_id, *from, *to, entry)
                .is_some(),
            ProposedEvent::Draw { player, .. } => self.state.players.get(player.0).is_some(),
            ProposedEvent::Connive { controller, .. } => {
                self.state.players.get(controller.0).is_some()
            }
            // CR 701.17b, 614.7: a player cannot mill an empty library.
            ProposedEvent::Mill { player, count } => {
                *count > 0
                    && self.state.players.get(player.0).is_some()
                    && self.library_from_top(*player).next().is_some()
            }
        }
    }

    fn current_zone_move(
        &self,
        object: ObjectId,
        from: Option<ZoneType>,
        to: ZoneType,
        entry: &ZoneEntry,
    ) -> Option<LatestAppearance> {
        if self.state.objects.get(object.slot()).is_none()
            || self.state.zones.zone_of(object) != from
            || (from == Some(to) && !(to == ZoneType::Library && entry.shuffle_library.is_some()))
            || *entry != entry.for_zone(to)
        {
            return None;
        }
        let appearance = self.latest_appearance(object)?;
        (to != ZoneType::Battlefield || self.battlefield_entry_face(object, entry).is_some())
            .then_some(appearance)
    }

    /// A damage source is the current object, a departed one with last known
    /// information, or an earlier incarnation of a real card: a resolved
    /// spell is the source of the delayed triggers it created (CR 603.7d)
    /// though no battlefield record of it exists.
    fn damage_source_is_known(&self, source: ObjectId) -> bool {
        self.state.live(source).is_some()
            || self.object_lki(source).is_some()
            || self
                .state
                .zones
                .generation(source.slot())
                .is_some_and(|current| source.generation() < current)
    }

    /// Replacements on a discard from hand. Sampling asks this same question
    /// about a printing provisionally assigned to that hand (including a
    /// printing currently hidden under a manifest).
    fn hand_replacements(
        &self,
        object: ObjectId,
        discard: Option<DiscardCause>,
    ) -> Vec<ReplacementCandidate> {
        let face = &self.state[object];
        let mut out = Vec::new();
        for (index, effect) in face
            .retained_base()
            .1
            .replacement_effects
            .iter()
            .enumerate()
        {
            let applies = match effect {
                ReplacementEffect::GraveyardInstead {
                    what: GraveyardMover::This,
                    ..
                } => true,
                ReplacementEffect::DiscardedInstead {
                    by, yours: false, ..
                } => {
                    matches!(discard, Some(DiscardCause::Effect { controller, .. }) if by.includes(face.owner, controller))
                }
                _ => false,
            };
            if applies {
                out.push(ReplacementCandidate::printed(object, index, effect.clone()));
            }
        }
        out.extend(matching_sources(
            self.functioning_replacements(None),
            self.graveyard_replacement_matcher(object, true),
        ));
        if let Some(DiscardCause::Effect {
            controller: causer, ..
        }) = discard
        {
            let discarder = face.owner;
            out.extend(
                self.matching_replacements(None, move |_, controller, effect| {
                    matches!(effect, ReplacementEffect::DiscardedInstead { by, yours: true, .. }
                    if controller == discarder && by.includes(discarder, causer))
                }),
            );
        }
        out
    }

    /// CR 614.1, 616.1: start with the proposed destination. An effect on
    /// the departing object competes with printed battlefield replacements.
    fn departure_replacements<'a, I: Iterator<Item = ReplacementSource<'a>> + 'a>(
        &'a self,
        object: ObjectId,
        from: Option<ZoneType>,
        to: ZoneType,
        entry: &ZoneEntry,
        sources: impl Fn() -> I,
    ) -> Vec<ReplacementCandidate> {
        let mut out = Vec::new();
        let graveyard = to == ZoneType::Graveyard;
        if graveyard && from == Some(ZoneType::Hand) {
            return self.hand_replacements(object, entry.discard);
        }
        if graveyard && from == Some(ZoneType::Battlefield) {
            let Ok(id) = self.lookup_current_permanent(object) else {
                return Vec::new();
            };
            let Some(permanent) = &self.state.permanents[id] else {
                return Vec::new();
            };
            out.extend(matching_sources(
                sources(),
                move |source, controller, effect| {
                    matches!(effect, ReplacementEffect::ExileIfWouldDie { whose, predicate, .. }
                    if whose.matches(controller, permanent.controller, || Some(self.state[object].owner))
                        && self.permanent_matches_predicate(id, predicate, Asker::Source(source)))
                },
            ));
        }
        let face = self.state.entry_object(object);
        let exile = ReplacementEffect::ExileInstead;
        if from == Some(ZoneType::Stack) {
            let spell = self.spell_on_stack(object);
            if graveyard && entry.resolving_adventure.is_some() {
                out.push(ReplacementCandidate::adventure_exile(
                    object,
                    &face.replacement_effects,
                ));
            }
            if graveyard && entry.rebound == Some(Rebound::Resolving) {
                out.push(ReplacementCandidate::rebound_exile(
                    object,
                    &face.replacement_effects,
                ));
            }
            use crate::state::permission::LeaveStack;
            if spell.is_some_and(|s| {
                s.leave_stack == LeaveStack::Exile
                    || graveyard && s.leave_stack == LeaveStack::ExileInsteadOfGraveyard
            }) {
                out.push(ReplacementCandidate::rule(
                    object,
                    &face.replacement_effects,
                    1,
                    exile.clone(),
                ));
            }
            if graveyard && entry.resolved_spell && self.state.effects.has_replacement() {
                out.extend(self.state.effects.on(object).filter_map(|record| {
                    match &record.modification {
                        Modification::Replacement(effect)
                            if matches!(**effect, ReplacementEffect::ExileOnResolve { .. }) =>
                        {
                            Some(ReplacementCandidate::effect_replacement(
                                object,
                                record,
                                record.controller,
                                (**effect).clone(),
                            ))
                        }
                        _ => None,
                    }
                }));
            }
        }
        if let Some(id) = self.state.permanent_of(object) {
            if graveyard
                && self.state.permanents[id]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::Finality)
                    > 0
            {
                out.push(ReplacementCandidate::rule(
                    object,
                    &self.copiable_printed(object).replacement_effects,
                    0,
                    exile.clone(),
                ));
            }
            for record in self
                .effects_on(id)
                .filter(|r| matches!(&r.modification, Modification::Replacement(e) if **e == exile))
            {
                out.push(ReplacementCandidate::effect_replacement(
                    object,
                    record,
                    record.controller,
                    exile.clone(),
                ));
            }
        }
        if !graveyard || self.is_face_down_in_exile(object) {
            return out;
        }
        let applies = self.graveyard_replacement_matcher(object, false);
        if self.state.effects.has_replacement() {
            let controller = self.source_controller(object).unwrap_or(face.owner);
            out.extend(matching_records(
                self.state.effects.on(object),
                |_| Some((object, controller)),
                &applies,
            ));
        }
        // An object's own text can function outside the battlefield. On the
        // battlefield both scopes read the active face and ability layer.
        if from != Some(ZoneType::Battlefield) {
            for (index, effect) in face.replacement_effects.iter().enumerate() {
                if matches!(
                    effect,
                    ReplacementEffect::GraveyardInstead {
                        what: GraveyardMover::This,
                        ..
                    }
                ) {
                    out.push(ReplacementCandidate::printed(object, index, effect.clone()));
                }
            }
        }
        out.extend(matching_sources(sources(), applies));
        out
    }

    fn matching_replacements<'a>(
        &'a self,
        controller: Option<PlayerId>,
        applies: impl Fn(ObjectId, PlayerId, &ReplacementEffect) -> bool + 'a,
    ) -> impl Iterator<Item = ReplacementCandidate> + 'a {
        matching_sources(self.functioning_replacements(controller), applies)
    }

    /// How many cards each instructed player draws after the replacements of
    /// the whole instruction (CR 121.2a), with the replacements that applied.
    /// Every `ModifyDraw` adds a fixed number, so their order cannot matter
    /// and nobody is asked. `already` replaced an event this instruction
    /// descends from (CR 614.5).
    pub(super) fn instructed_draws(
        &self,
        instruction: impl IntoIterator<Item = (PlayerId, usize)>,
        already: &[ReplacementId],
    ) -> (VecDeque<(PlayerId, usize)>, Vec<(PlayerId, ReplacementId)>) {
        let mut owed = VecDeque::new();
        let mut applied = Vec::new();
        for (player, mut count) in instruction {
            // "Would draw one or more cards": nothing to replace otherwise.
            if count > 0 {
                for (source, controller, index, effect) in self.functioning_replacements(None) {
                    let ReplacementEffect::ModifyDraw { who, additional } = effect else {
                        continue;
                    };
                    let identity =
                        ReplacementCandidate::printed(source, index, effect.clone()).identity;
                    if who.includes(controller, player) && !already.contains(&identity) {
                        count += additional;
                        applied.push((player, identity));
                    }
                }
            }
            owed.push_back((player, count));
        }
        (owed, applied)
    }

    /// Whether `player` skips `what` (CR 614.10): the starting player's first
    /// draw step (CR 103.8a), a printed replacement, or a record on a player.
    pub(super) fn skips(&self, player: PlayerId, what: Skipped) -> bool {
        if what == Skipped::Step(TurnStep::Draw)
            && self.state.turn.turn_number == 1
            && player == self.active_player()
        {
            return true;
        }
        self.may_have_board_feature(BoardFeature::Skip)
            && self.with_layer_board(|board| board.arithmetic.skip_replacements)
            && self
                .matching_replacements(None, |_, you, effect| effect.skips(you, player, what))
                .next()
                .is_some()
            || self.state.effects.has_replacement() && self.record_skips(player, what)
    }

    fn graveyard_replacement_matcher(
        &self,
        object: ObjectId,
        in_hand: bool,
    ) -> impl Fn(ObjectId, PlayerId, &ReplacementEffect) -> bool + '_ {
        let face = self.state.entry_object(object);
        // CR 108.4a: a card with no controller (hand, library) is asked
        // about its owner.
        let mover_controller = self
            .lookup_current_permanent(object)
            .ok()
            .and_then(|id| self.state.permanents[id].as_ref().map(|p| p.controller))
            .or_else(|| self.spell_controller(object))
            .unwrap_or(face.owner);
        move |source, controller, effect| match effect {
            ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::This,
                ..
            } => !in_hand && source == object,
            ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::ThisPermanent,
                ..
            } => !in_hand && source == object && self.state.permanent_of(object).is_some(),
            ReplacementEffect::GraveyardInstead {
                what:
                    GraveyardMover::Matching {
                        whose,
                        predicate,
                        include_tokens,
                    },
                ..
            } => {
                (face.is_card() || (*include_tokens && face.kind() == ObjectKind::Token))
                    && whose.matches(controller, mover_controller, || Some(face.owner))
                    && if in_hand {
                        self.printing_matches_predicate(object, predicate, Asker::Source(source))
                    } else {
                        self.object_matches_predicate(object, predicate, Asker::Source(source))
                    }
            }
            _ => false,
        }
    }

    pub(super) fn draw_replacements(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = ReplacementCandidate> + '_ {
        // "Except the first one you draw in each of your draw steps."
        let first_in_draw_step = player == self.active_player()
            && self.state.turn.current_step_kind() == super::turn::StepKind::Draw
            && !self.state.turn.active_drew_this_step;
        self.matching_replacements(None, move |_, controller, effect| {
            matches!(effect, ReplacementEffect::DrawInstead {
                who,
                except_first_in_draw_step,
                ..
            } if who.includes(controller, player)
                && !(*except_first_in_draw_step && first_in_draw_step))
        })
    }

    fn collect_replacements(
        &self,
        event: &ProposedEvent,
        entering: Option<&ProspectiveEntry<'_>>,
    ) -> Vec<ReplacementCandidate> {
        match event {
            ProposedEvent::ZoneMove {
                object_id,
                from,
                to,
                entry,
            } => self.zone_move_replacements(*object_id, *from, *to, entry, entering),
            ProposedEvent::Destroy {
                target,
                cause,
                cant_regenerate,
            } => self.destruction_replacements(*target, *cause, *cant_regenerate),
            ProposedEvent::LifeChange { player, delta, .. }
                if *delta > 0 && self.can_gain_life(*player) =>
            {
                self.matching_replacements(None, |_, controller, effect| {
                    matches!(effect, ReplacementEffect::ModifyLifeGain { who, .. }
                        if who.includes(controller, *player))
                })
                .collect()
            }
            ProposedEvent::Mill { player, count } if *count > 0 => self
                .matching_replacements(None, |_, controller, effect| {
                    matches!(effect, ReplacementEffect::ModifyMill { who, .. }
                        if who.includes(controller, *player))
                })
                .collect(),
            ProposedEvent::CreateTokens {
                controller,
                count,
                definition,
                added,
                ..
            } if *count > 0 => {
                let applies = |source, you, effect: &ReplacementEffect| match effect {
                    ReplacementEffect::MultiplyTokens { controlled_by, .. } => {
                        controlled_by.includes(you, *controller)
                    }
                    _ if you != *controller => false,
                    ReplacementEffect::ReplaceTokenCreation {
                        with: TokenReplacement::CopyOfAttached,
                        ..
                    } if self.attached_host(source).is_none() => false,
                    ReplacementEffect::AddTokens { predicate, .. }
                    | ReplacementEffect::ReplaceTokenCreation { predicate, .. } => self
                        .with_predicate_source(Asker::Source(source), predicate, |source| {
                            definition.matches(predicate, source)
                                || added
                                    .as_deref()
                                    .into_iter()
                                    .flatten()
                                    .any(|(extra, _)| extra.matches(predicate, source))
                        }),
                    _ => false,
                };
                let mut out: Vec<_> = self.matching_replacements(None, &applies).collect();
                if self.state.effects.has_replacement() {
                    out.extend(matching_records(
                        self.player_effects(*controller),
                        |record| Some((record.source_object?, *controller)),
                        applies,
                    ));
                }
                out
            }
            ProposedEvent::Damage {
                source,
                target,
                combat,
                amount,
            } if *amount > 0 => self.damage_replacements(*source, *target, *combat),
            ProposedEvent::CounterChange {
                target,
                kind,
                provenance,
                delta,
                by,
            } if *delta > 0 => {
                let Ok(id) = self.lookup_current_permanent(*target) else {
                    return Vec::new();
                };
                let controller = self.state.permanents[id]
                    .as_ref()
                    .expect("current target")
                    .controller;
                self.counter_replacements(
                    controller,
                    provenance.is_effect(),
                    *by,
                    |source, affected, predicate| {
                        affected.is_none_or(|k| k == *kind)
                            && self.permanent_matches_predicate(
                                id,
                                predicate,
                                Asker::Source(source),
                            )
                    },
                )
                .collect()
            }
            ProposedEvent::Draw { player, .. } => self.draw_replacements(*player).collect(),
            ProposedEvent::Connive {
                conniver,
                controller,
            } => self
                .matching_replacements(None, |source, source_controller, effect| {
                    matches!(effect, ReplacementEffect::ConniveInstead {
                        whose,
                        predicate,
                        ..
                    } if whose.matches(source_controller, *controller, || self.object_owner(*conniver))
                        && self.recorded_object_matches_predicate(
                            *conniver,
                            predicate,
                            Asker::Source(source),
                        ))
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Whether moving `object` from `from` to the graveyard of `player`
    /// leaves a card there with no replacement to apply (CR 614.1). A token
    /// is never such a card: it can't move from the graveyard (CR 111.8).
    pub(crate) fn joins_graveyard_unreplaced(
        &self,
        player: PlayerId,
        object: ObjectId,
        from: ZoneType,
    ) -> bool {
        self.card_arrives_in_graveyard(player, object, from, || self.functioning_replacements(None))
    }

    fn card_arrives_in_graveyard<'a, I: Iterator<Item = ReplacementSource<'a>> + 'a>(
        &'a self,
        player: PlayerId,
        object: ObjectId,
        from: ZoneType,
        sources: impl Fn() -> I,
    ) -> bool {
        self.state[object].owner == player
            && self.state.card_of(object).is_some()
            && self
                .departure_replacements(
                    object,
                    Some(from),
                    ZoneType::Graveyard,
                    &Default::default(),
                    sources,
                )
                .is_empty()
    }

    /// All candidates in one sacrifice decision see the same functioning
    /// sources. Each permanent still checks its own predicates and redirects.
    pub(super) fn sacrifice_feeds_graveyard(
        &self,
        player: PlayerId,
    ) -> impl Fn(PermanentId) -> bool + '_ {
        let sources = LazyCell::new(|| self.functioning_replacements(None).collect::<Vec<_>>());
        move |id| {
            self.permanent_object(id).is_some_and(|object| {
                self.card_arrives_in_graveyard(player, object, ZoneType::Battlefield, || {
                    sources.iter().copied()
                })
            })
        }
    }

    fn zone_move_replacements(
        &self,
        object: ObjectId,
        from: Option<ZoneType>,
        to: ZoneType,
        entry: &ZoneEntry,
        entering: Option<&ProspectiveEntry<'_>>,
    ) -> Vec<ReplacementCandidate> {
        let mut candidates = entering.map_or_else(Vec::new, |entering| {
            self.battlefield_entry_replacements(entering)
        });
        if to != ZoneType::Exile {
            candidates.extend(self.departure_replacements(object, from, to, entry, || {
                self.functioning_replacements(None)
            }));
        }
        // An earlier entry replacement may supply the first counters. Entry
        // counters, including intrinsic loyalty, are placed by effects (CR 614.16).
        if let Some(entering) = entering.filter(|_| !entry.counters.is_empty()) {
            candidates.extend(self.counter_replacements(
                self.entry_controller(object, entry),
                true,
                Some(self.entry_controller(object, entry)),
                |source, affected, predicate| {
                    entry
                        .counters
                        .iter()
                        .any(|(kind, count)| count > 0 && affected.is_none_or(|k| k == kind))
                        && entering.matches(predicate, source)
                },
            ));
        }
        candidates
    }

    /// Counter replacements (CR 614.16) on a permanent `controller`
    /// controls: printed ones, and those an effect gave that player.
    fn counter_replacements<'a>(
        &'a self,
        controller: PlayerId,
        from_effect: bool,
        by: Option<PlayerId>,
        applies: impl Fn(ObjectId, Option<CounterKind>, &crate::state::predicate::CardPredicate) -> bool
            + Copy
            + 'a,
    ) -> impl Iterator<Item = ReplacementCandidate> + 'a {
        let matches = move |source: ObjectId, you: PlayerId, effect: &ReplacementEffect| {
            matches!(effect, ReplacementEffect::ModifyCounters { controlled_by, kind, predicate, effects_only, who, .. }
                if controlled_by.includes(you, controller)
                    && (!effects_only || from_effect)
                    && (who.is_any() || by.is_some_and(|by| who.includes(you, by)))
                    && applies(source, *kind, predicate))
        };
        let records = self.state.effects.has_replacement().then(|| {
            matching_records(
                self.player_effects(controller),
                move |record| Some((record.source_object?, controller)),
                matches,
            )
        });
        self.matching_replacements(None, matches)
            .chain(records.into_iter().flatten())
    }

    /// Replacement and prevention effects for one damage event. While
    /// damage can't be prevented, prevention effects don't apply and other
    /// replacements still do (CR 615.12).
    fn damage_replacements(
        &self,
        damage_source: Option<ObjectId>,
        target: ProposedDamageTarget,
        combat: bool,
    ) -> Vec<ReplacementCandidate> {
        let mut candidates = self.damage_replacement_candidates(damage_source, target, combat);
        if candidates.iter().any(|candidate| {
            candidate
                .effect
                .declared()
                .is_some_and(|e| e.prevents_damage())
        }) && !self.damage_can_be_prevented(combat)
        {
            // A shield counter still comes off; the damage is dealt anyway.
            candidates.retain(|candidate| {
                !candidate
                    .effect
                    .declared()
                    .is_some_and(|e| e.prevents_damage())
                    || candidate
                        .effect
                        .declared()
                        .is_some_and(|e| e.removes_shield_counter())
            });
        }
        candidates
    }

    fn damage_replacement_candidates(
        &self,
        damage_source: Option<ObjectId>,
        target: ProposedDamageTarget,
        combat: bool,
    ) -> Vec<ReplacementCandidate> {
        let Some(affected_controller) = self.damage_target_controller(target) else {
            return Vec::new();
        };
        let applies = |source, controller, effect: &ReplacementEffect| {
            let ReplacementEffect::ModifyDamage {
                source: dealer,
                recipient,
                kind,
                transform,
            } = effect
            else {
                return false;
            };
            kind.includes(combat)
                && self.damage_transform_applies(transform, source, target)
                && self.damage_source_matches(dealer, controller, source, damage_source)
                && self.damage_recipient_matches(
                    recipient,
                    controller,
                    source,
                    target,
                    affected_controller,
                )
        };
        let mut out: Vec<_> = self.matching_replacements(None, &applies).collect();
        let damaged_object = match target {
            ProposedDamageTarget::Object(object) => Some(object),
            ProposedDamageTarget::Player(_) => None,
        };
        let has_records = self.state.effects.has_replacement();
        if has_records {
            if let Some(dealer) = damage_source {
                out.extend(matching_records(
                    self.state.effects.on(dealer),
                    |record| {
                        Some((
                            dealer,
                            self.source_controller(dealer).unwrap_or(record.controller),
                        ))
                    },
                    &applies,
                ));
            }
            out.extend(matching_records(
                self.player_effects(affected_controller),
                |record| {
                    Some((
                        record.source_object.or(damaged_object).or(damage_source)?,
                        affected_controller,
                    ))
                },
                &applies,
            ));
        }
        let Some(object) = damaged_object else {
            self.add_player_protection(&mut out, affected_controller, damage_source);
            return out;
        };
        let id = self.state.permanent_of(object).expect("live damage target");
        let view = self.layer_view(id);
        let targeting_source = LazyCell::new(|| {
            let source = damage_source?;
            Some(self.targeting_source(self.source_controller(source)?, source))
        });
        let protected = self.state.permanents[id]
            .as_ref()
            .expect("live damage target")
            .controller;
        for (index, ability) in view.static_abilities.iter().enumerate() {
            if targeting_source
                .as_ref()
                .is_some_and(|source| source.is_warded_off_by(ability, protected))
            {
                out.push(ReplacementCandidate::static_protection(object, index));
            }
        }
        if self.state.permanents[id]
            .as_ref()
            .is_some_and(|permanent| permanent.counter_count(CounterKind::Shield) > 0)
        {
            out.push(ReplacementCandidate::rule(
                object,
                &self.copiable_printed(object).replacement_effects,
                0,
                ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(),
                    recipient: DamageRecipient::This,
                    kind: DamageKind::Any,
                    transform: DamageTransform::PreventAndRemoveCounters {
                        kind: CounterKind::Shield,
                        then: Vec::new(),
                    },
                },
            ));
        }
        if has_records && damaged_object != damage_source {
            out.extend(matching_records(
                self.state.effects.on(object),
                |_| Some((object, affected_controller)),
                applies,
            ));
        }
        out
    }

    fn add_player_protection(
        &self,
        candidates: &mut Vec<ReplacementCandidate>,
        player: PlayerId,
        damage_source: Option<ObjectId>,
    ) {
        let board = self.layer_board();
        let source = LazyCell::new(|| {
            let source = damage_source?;
            Some(self.targeting_source(self.source_controller(source)?, source))
        });
        let protects = |modification: &Modification| match modification {
            // Matching `Protection` first keeps other grants from forcing `source`.
            Modification::GrantStatic(ability) => {
                matches!(**ability, StaticAbility::Protection(_))
                    // Only protection from everything holds with no source to read.
                    && (ability.protects_from(|_| false)
                        || source
                            .as_ref()
                            .is_some_and(|source| source.is_warded_off_by(ability, player)))
            }
            _ => false,
        };
        let statics = board.player_modifications[player.0]
            .iter()
            .filter(|rule| protects(&rule.modification) && rule.applies(self))
            .map(|rule| ReplacementCandidate::static_protection(rule.source, rule.slot));
        let records = self
            .player_effects(player)
            .filter(|record| protects(&record.modification))
            .filter_map(|record| {
                Some(ReplacementCandidate::effect_replacement(
                    record.source_object.or(damage_source)?,
                    record,
                    player,
                    prevent_all_damage(),
                ))
            });
        candidates.extend(statics.chain(records));
    }

    /// A counter-removal prevention applies only while the damaged permanent
    /// has such a counter, read before anything in the batch commits.
    fn damage_transform_applies(
        &self,
        transform: &DamageTransform,
        replacement_source: ObjectId,
        target: ProposedDamageTarget,
    ) -> bool {
        let kind = match transform {
            DamageTransform::PreventAndRemoveCounters { kind, .. } => kind,
            DamageTransform::RedirectToSource => {
                return self.state.permanent_of(replacement_source).is_some();
            }
            DamageTransform::RedirectToAttached => {
                return self.attached_host(replacement_source).is_some();
            }
            DamageTransform::PreventAndAddCounters { .. } => {
                return matches!(target, ProposedDamageTarget::Object(_));
            }
            _ => return true,
        };
        let ProposedDamageTarget::Object(object) = target else {
            return false;
        };
        self.state
            .permanent_of(object)
            .and_then(|id| self.state.permanents[id].as_ref())
            .is_some_and(|permanent| permanent.counter_count(*kind) > 0)
    }

    fn battlefield_entry_replacements(
        &self,
        entering: &ProspectiveEntry<'_>,
    ) -> Vec<ReplacementCandidate> {
        let (object, entry) = (entering.object, entering.entry);
        // Entry conditions read the prospective controller, including
        // a spell or reanimation controlled by someone other than its owner.
        let entering_controller = self.entry_controller(object, entry);
        let mut entries: Vec<_> = self
            .own_entry_replacements(entering)
            .iter()
            .enumerate()
            .filter_map(|(definition_index, effect)| {
                let effect = match effect {
                    ReplacementEffect::EntersAsCopy {
                        on: EntryCopyScope::This(_),
                        ..
                    } => effect.clone(),
                    _ if self.replaces_own_entry(effect, object, entry, entering_controller) => {
                        effect.clone()
                    }
                    ReplacementEffect::EntersTappedUnless(EntryUnless::Condition(condition))
                        if !self.entry_condition(
                            Some(condition),
                            object,
                            entry,
                            entering_controller,
                            object,
                        ) =>
                    {
                        ReplacementEffect::enters_tapped()
                    }
                    ReplacementEffect::EntersTappedUnless(EntryUnless::Pay(_)) => effect.clone(),
                    _ => return None,
                };
                let mut candidate = ReplacementCandidate::printed(object, definition_index, effect);
                if matches!(
                    candidate.effect,
                    CandidateEffect::Declared(ReplacementEffect::EntersAsCopy { .. })
                ) {
                    candidate.identity = self.own_entry_copy_id(object, definition_index);
                }
                Some(candidate)
            })
            .collect();
        // CR 306.5b, 715.3a and 702.63a look at the face that will enter,
        // including a face chosen by an earlier copy replacement. Each
        // instance of vanishing adds its own counters (CR 702.63b).
        if let Some(face) = self.battlefield_entry_face(object, entry) {
            let loyalty = face
                .loyalty
                .filter(|&n| n > 0 && face.types.is_planeswalker());
            let lore = face.is_saga().then_some(1);
            let vanishing = face.statics.iter().filter_map(|ability| match ability {
                StaticAbility::Vanishing(n) if *n > 0 => Some((CounterKind::Time, Some(*n as i32))),
                _ => None,
            });
            for (offset, (kind, count)) in
                [(CounterKind::Loyalty, loyalty), (CounterKind::Lore, lore)]
                    .into_iter()
                    .chain(vanishing)
                    .enumerate()
            {
                if let Some(count) = count {
                    entries.push(ReplacementCandidate::rule(
                        object,
                        &face.replacement_effects,
                        offset,
                        ReplacementEffect::EntersWithCounters {
                            tapped_if: None,
                            on: EntryScope::This,
                            kind,
                            count: EffectValue::Fixed(count),
                            condition: None,
                        },
                    ));
                }
            }
        }
        if self.state.effects.has_replacement() {
            entries.extend(matching_records(
                self.state.effects.on(object),
                |_| Some((object, entering_controller)),
                |_, controller, effect| self.replaces_own_entry(effect, object, entry, controller),
            ));
        }
        // Keep own replacements before battlefield/command-zone grants.
        let first_grant = entries.len();
        entries.extend(
            self.matching_replacements(None, |source, controller, effect| {
                let condition = match effect {
                    ReplacementEffect::EntersAsCopy {
                        on: EntryCopyScope::Matching { whose, predicate },
                        ..
                    } => {
                        return whose.matches(controller, entering_controller, || {
                            Some(self.state.entry_object(object).owner)
                        }) && entering.matches(predicate, source)
                            && self.entry_condition(None, object, entry, controller, source);
                    }
                    ReplacementEffect::EntersTapped { on }
                    | ReplacementEffect::EntersAttacking { on }
                    | ReplacementEffect::EntersUntapped { on }
                    | ReplacementEffect::Riot { on } => {
                        return self.entry_scope_matches(
                            on,
                            source,
                            controller,
                            entering,
                            entering_controller,
                        );
                    }
                    ReplacementEffect::EntersWithCounters { on, condition, .. } => {
                        if !self.entry_scope_matches(
                            on,
                            source,
                            controller,
                            entering,
                            entering_controller,
                        ) {
                            return false;
                        }
                        condition.as_ref()
                    }
                    _ => return false,
                };
                self.entry_condition(condition, object, entry, controller, source)
            }),
        );
        // Preserve choice indices for external enter-untapped effects.
        entries[first_grant..].sort_by_key(|candidate| {
            matches!(
                candidate.effect,
                CandidateEffect::Declared(ReplacementEffect::EntersUntapped { .. })
            )
        });
        entries
    }

    fn replaces_own_entry(
        &self,
        effect: &ReplacementEffect,
        object: ObjectId,
        entry: &ZoneEntry,
        controller: PlayerId,
    ) -> bool {
        match effect {
            ReplacementEffect::EntersPrepared
            | ReplacementEffect::EntersTapped {
                on: EntryScope::This,
            }
            | ReplacementEffect::EntersUntapped {
                on: EntryScope::This,
            } => true,
            ReplacementEffect::Riot {
                on: EntryScope::This,
            } => true,
            ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                condition,
                ..
            } => self.entry_condition(condition.as_ref(), object, entry, controller, object),
            _ => false,
        }
    }

    /// Whether a battlefield source's `scope` covers the entering permanent
    /// (CR 614.12). `EntryScope::This` is the entering object's own text,
    /// collected by `own_entry_replacements`.
    fn entry_scope_matches(
        &self,
        scope: &EntryScope,
        source: ObjectId,
        controller: PlayerId,
        entering: &ProspectiveEntry<'_>,
        entering_controller: PlayerId,
    ) -> bool {
        match scope {
            EntryScope::This => false,
            EntryScope::Matching { whose, predicate } => {
                whose.matches(controller, entering_controller, || {
                    Some(self.state.entry_object(entering.object).owner)
                }) && entering.matches(predicate, source)
            }
            EntryScope::EnchantedPlayer(predicate) => {
                self.lookup_current_permanent(source)
                    .ok()
                    .and_then(|aura| self.state.permanents[aura].as_ref())
                    .and_then(|aura| aura.attached_player())
                    == Some(entering_controller)
                    && entering.matches(predicate, source)
            }
        }
    }

    fn damage_target_controller(&self, target: ProposedDamageTarget) -> Option<PlayerId> {
        match target {
            ProposedDamageTarget::Player(player) => Some(player),
            ProposedDamageTarget::Object(object_ref) => {
                let permanent_id = self.lookup_current_permanent(object_ref).ok()?;
                self.state.permanents[permanent_id]
                    .as_ref()
                    .map(|permanent| permanent.controller)
            }
        }
    }

    fn entry_condition(
        &self,
        condition: Option<&crate::state::ability::Condition>,
        object: ObjectId,
        entry: &ZoneEntry,
        controller: PlayerId,
        source: ObjectId,
    ) -> bool {
        match condition {
            Some(crate::state::ability::Condition::CastFrom { zone, owner }) => entry
                .spell
                .as_ref()
                .and_then(|spell| spell.cast_origin())
                .is_some_and(|from| {
                    self.cast_from_matches(object, controller, from, *zone, *owner)
                }),
            Some(condition) => {
                let frame = entry.replacement_frame(controller, source);
                self.check_condition(condition, controller, Some(&frame))
            }
            None => true,
        }
    }

    fn damage_source_matches(
        &self,
        filter: &DamageSource,
        controller: PlayerId,
        replacement_source: ObjectId,
        damage_source: Option<ObjectId>,
    ) -> bool {
        match filter {
            DamageSource::This => damage_source == Some(replacement_source),
            DamageSource::Exact(chosen) => damage_source == Some(*chosen),
            // Pinned to `Exact` before any record exists.
            DamageSource::Selected => false,
            DamageSource::Attached => {
                let host = self
                    .state
                    .permanent_of(replacement_source)
                    .and_then(|id| self.attached_permanent(id))
                    .and_then(|id| self.permanent_object(id));
                damage_source.is_some() && damage_source == host
            }
            DamageSource::Matching { whose, predicate } => self.damage_source_in_scope(
                *whose,
                predicate.as_deref(),
                controller,
                replacement_source,
                damage_source,
            ),
        }
    }

    fn damage_recipient_matches(
        &self,
        recipient: &DamageRecipient,
        controller: PlayerId,
        replacement_source: ObjectId,
        target: ProposedDamageTarget,
        affected_controller: PlayerId,
    ) -> bool {
        match recipient {
            DamageRecipient::This => target == ProposedDamageTarget::Object(replacement_source),
            DamageRecipient::Matching {
                players,
                whose,
                permanents,
                another,
            } => match target {
                ProposedDamageTarget::Player(player) => {
                    players.is_some_and(|actor| actor.includes(controller, player))
                }
                ProposedDamageTarget::Object(object) => {
                    let Some(predicate) = permanents else {
                        return false;
                    };
                    (!another || object != replacement_source)
                        && whose.matches(controller, affected_controller, || {
                            self.object_owner(object)
                        })
                        && self.object_matches_predicate(
                            object,
                            predicate,
                            Asker::Source(replacement_source),
                        )
                }
            },
        }
    }

    /// Automatic and player-chosen replacements consume their identity together
    /// with the transformation, so neither path can offer it a second time.
    fn apply_replacement(&mut self, pending: &mut PendingEvent, candidate: &ReplacementCandidate) {
        let identity = candidate.identity;
        if candidate.printed && self.ability_coverage.is_some() {
            if let Some(key) = self.coverage_replacement(identity) {
                self.coverage_sink().count(key).applied += 1;
            }
        }
        pending.applied.push(identity);
        let effect = match &candidate.effect {
            CandidateEffect::Declared(effect) => effect,
            CandidateEffect::AdventureExile => {
                if let ProposedEvent::ZoneMove { to, entry, .. } = &mut pending.event {
                    *to = ZoneType::Exile;
                    entry.adventure_player = entry.resolving_adventure.take();
                    // An exiled card takes no graveyard terms; a leftover
                    // one would make the proposal read as stale.
                    entry.resolved_spell = false;
                }
                return;
            }
            CandidateEffect::ReboundExile => {
                if let ProposedEvent::ZoneMove { to, entry, .. } = &mut pending.event {
                    *to = ZoneType::Exile;
                    *entry = entry.for_zone(*to);
                    entry.rebound = Some(Rebound::Exiled);
                }
                return;
            }
        };
        if let ReplacementEffect::EntersAsCopy {
            on: EntryCopyScope::Matching { .. },
            tapped,
            exceptions,
            additional_counters,
            copied_counters,
            ..
        } = effect
        {
            self.apply_entry_copy(
                pending,
                candidate.identity.source,
                *tapped,
                exceptions,
                additional_counters.as_ref(),
                *copied_counters,
            );
            return;
        }
        match (&mut pending.event, effect) {
            (ProposedEvent::Destroy { .. }, ReplacementEffect::Regenerate) => {
                pending.regeneration = identity.effect;
                pending.suppressed = true;
            }
            (ProposedEvent::Destroy { .. }, ReplacementEffect::ShieldDestruction) => {
                pending.counter_removal = Some(Box::new(ReplacedCounterRemoval {
                    source: identity.source,
                    kind: CounterKind::Shield,
                    amount: 1,
                    then: Vec::new(),
                    heal: false,
                }));
                pending.suppressed = true;
            }
            (
                ProposedEvent::Destroy { target, .. },
                ReplacementEffect::DestroyInstead { remove, .. },
            ) => {
                let amount = self
                    .lookup_current_permanent(*target)
                    .ok()
                    .and_then(|id| self.state.permanents[id].as_ref())
                    .map_or(0, |permanent| permanent.counter_count(*remove));
                pending.counter_removal = Some(Box::new(ReplacedCounterRemoval {
                    source: candidate.identity.source,
                    kind: *remove,
                    amount,
                    then: Vec::new(),
                    heal: true,
                }));
                pending.suppressed = true;
            }
            (
                ProposedEvent::ZoneMove { to, entry, .. },
                ReplacementEffect::GraveyardInstead {
                    to: redirect,
                    counter,
                    ..
                },
            ) => {
                *to = match *redirect {
                    ReplacementZone::Exile => ZoneType::Exile,
                    ReplacementZone::OwnerLibrary { end, reveal } => {
                        entry.library_end = end;
                        if end.is_none() {
                            entry.shuffle_library = Some(reveal);
                        }
                        ZoneType::Library
                    }
                };
                *entry = entry.for_zone(*to);
                if let Some(counter) = counter {
                    entry.counters.change(*counter, 1);
                }
            }
            (
                ProposedEvent::ZoneMove { to, entry, .. },
                ReplacementEffect::ExileOnResolve { counter },
            ) => {
                *to = ZoneType::Exile;
                *entry = entry.for_zone(*to);
                entry.counters.change(*counter, 1);
            }
            (ProposedEvent::ZoneMove { to, entry, .. }, ReplacementEffect::ExileInstead) => {
                *to = ZoneType::Exile;
                *entry = entry.for_zone(*to);
            }
            (
                ProposedEvent::ZoneMove { to, entry, .. },
                ReplacementEffect::ExileIfWouldDie {
                    then,
                    linked,
                    gain_life,
                    ..
                },
            ) => {
                *to = ZoneType::Exile;
                *entry = entry.for_zone(*to);
                let source = candidate.identity.source;
                if *linked || *gain_life > 0 {
                    if let Some(controller) = self.source_controller(source) {
                        pending.exile_link = Some(Box::new(ExileLinkGain {
                            source,
                            controller,
                            linked: *linked,
                            gain_life: *gain_life,
                        }));
                    }
                }
                if let (false, Some(controller)) = (then.is_empty(), self.source_controller(source))
                {
                    pending.reflexive = Some(Box::new(ReflexiveTrigger {
                        source,
                        controller,
                        effects: then.clone(),
                        context: None,
                        player: None,
                        amount: 0,
                    }));
                }
            }
            (
                ProposedEvent::LifeChange { delta, .. },
                ReplacementEffect::ModifyLifeGain {
                    multiplier,
                    additional,
                    ..
                },
            ) => {
                *delta = delta
                    .saturating_mul(*multiplier)
                    .saturating_add(*additional);
            }
            (
                ProposedEvent::Mill { count, .. },
                ReplacementEffect::ModifyMill {
                    multiplier,
                    additional,
                    ..
                },
            ) => {
                *count = count
                    .saturating_mul(*multiplier)
                    .saturating_add(*additional)
                    .max(0);
            }
            (
                ProposedEvent::ZoneMove {
                    object_id, entry, ..
                },
                ReplacementEffect::DiscardedInstead { to, .. },
            ) => {
                pending.event = self.zone_move_proposal(*object_id, *to, entry.clone());
            }
            (
                ProposedEvent::Damage {
                    source: dealer,
                    amount,
                    target,
                    combat,
                },
                ReplacementEffect::ModifyDamage { transform, .. },
            ) => match transform {
                DamageTransform::PreventNext { then } => {
                    // Damage already reduced to zero is not dealt, so it
                    // does not use the shield up (CR 615.1a).
                    if *amount > 0 && self.damage_can_be_prevented(*combat) {
                        let source = candidate.identity.source;
                        if let Some(controller) = candidate.effect_controller {
                            pending.reflexive = Some(Box::new(ReflexiveTrigger {
                                source,
                                controller,
                                effects: then.clone(),
                                context: None,
                                player: dealer.and_then(|dealer| self.source_controller(dealer)),
                                amount: *amount,
                            }));
                        }
                        *amount = 0;
                        self.state
                            .effects
                            .retain(|record| Some(record.timestamp) != identity.effect);
                    }
                }
                DamageTransform::RedirectToSource => {
                    *target = ProposedDamageTarget::Object(candidate.identity.source);
                }
                DamageTransform::RedirectToAttached => {
                    if let Some(host) = self.attached_host(candidate.identity.source) {
                        *target = ProposedDamageTarget::Object(host);
                    }
                }
                DamageTransform::PreventAndAddCounters { kind } => {
                    if *amount > 0 {
                        let by = candidate
                            .effect_controller
                            .or_else(|| self.source_controller(candidate.identity.source));
                        pending.counter_gain = Some((*kind, std::mem::take(amount), by));
                    }
                }
                DamageTransform::PreventAll => *amount = 0,
                DamageTransform::Prevent(prevented) => {
                    *amount = amount.saturating_sub_unsigned(*prevented).max(0);
                }
                DamageTransform::Double => *amount = amount.saturating_mul(2),
                DamageTransform::Triple => *amount = amount.saturating_mul(3),
                // Damage reduced to zero is no longer dealt (release notes).
                DamageTransform::Add(additional) if *amount > 0 => {
                    let source = candidate.identity.source;
                    let controller = candidate
                        .effect_controller
                        .or_else(|| self.source_controller(source))
                        .unwrap_or(PlayerId(0));
                    let added = self
                        .bound_value(additional, controller, Some(source), None)
                        .max(0);
                    *amount = amount.saturating_add(added);
                }
                DamageTransform::Add(_) => {}
                DamageTransform::HealPriorDamage => {
                    if let ProposedDamageTarget::Object(object) = *target {
                        pending.heal_prior = Some(object);
                    }
                }
                DamageTransform::PreventAndRemoveCounters { kind, then } => {
                    let unpreventable = !self.damage_can_be_prevented(*combat);
                    pending.counter_removal = Some(Box::new(ReplacedCounterRemoval {
                        source: candidate.identity.source,
                        kind: *kind,
                        // A shield counter (CR 122.1c) takes one counter
                        // however much damage it prevents; when the damage
                        // can't be prevented it is dealt and the counter
                        // still comes off (CR 615.12).
                        amount: match kind {
                            CounterKind::Shield if unpreventable => 1,
                            CounterKind::Shield => std::mem::take(amount).min(1),
                            _ => std::mem::take(amount),
                        },
                        then: then.clone(),
                        heal: false,
                    }));
                }
            },
            (
                ProposedEvent::CreateTokens {
                    definition, added, ..
                },
                ReplacementEffect::ReplaceTokenCreation {
                    with, predicate, ..
                },
            ) => {
                let replacement = match with {
                    TokenReplacement::Token(key) => TokenSource::Registered {
                        key: key.clone(),
                        base_pt: None,
                    },
                    TokenReplacement::CopyOfAttached => {
                        let Some(host) = self.attached_host(candidate.identity.source) else {
                            return;
                        };
                        TokenSource::Copy {
                            values: self.copiable_values(host),
                            exceptions: Vec::new(),
                        }
                    }
                };
                let asker = Asker::Source(candidate.identity.source);
                for (source, _) in added.as_deref_mut().into_iter().flatten() {
                    if self
                        .with_predicate_source(asker, predicate, |p| source.matches(predicate, p))
                    {
                        *source = replacement.clone();
                    }
                }
                if self
                    .with_predicate_source(asker, predicate, |p| definition.matches(predicate, p))
                {
                    **definition = replacement;
                }
            }
            (
                ProposedEvent::CreateTokens { count, added, .. },
                ReplacementEffect::MultiplyTokens { multiplier, .. },
            ) => {
                *count = count.saturating_mul(*multiplier).max(0);
                for (_, extra) in added.as_deref_mut().into_iter().flatten() {
                    *extra = extra.saturating_mul(*multiplier).max(0);
                }
            }
            (
                ProposedEvent::CreateTokens { added, .. },
                ReplacementEffect::AddTokens { token, count, .. },
            ) => {
                added.get_or_insert_with(Default::default).push((
                    TokenSource::Registered {
                        key: token.clone(),
                        base_pt: None,
                    },
                    *count,
                ));
            }
            (
                ProposedEvent::CounterChange {
                    delta, provenance, ..
                },
                ReplacementEffect::ModifyCounters {
                    multiplier,
                    additional,
                    ..
                },
            ) => {
                provenance.replaced = true;
                *delta = delta
                    .saturating_mul(*multiplier)
                    .saturating_add(*additional)
                    .max(0);
            }
            (
                ProposedEvent::ZoneMove { entry, .. },
                ReplacementEffect::ModifyCounters {
                    kind,
                    multiplier,
                    additional,
                    ..
                },
            ) => {
                let kinds: Vec<_> = entry
                    .counters
                    .iter()
                    .filter(|(placed, count)| *count > 0 && kind.is_none_or(|kind| kind == *placed))
                    .collect();
                for (kind, count) in kinds {
                    let replaced = count
                        .saturating_mul(*multiplier)
                        .saturating_add(*additional)
                        .max(0);
                    entry.counters.change(kind, replaced - count);
                }
            }
            (ProposedEvent::ZoneMove { entry, .. }, ReplacementEffect::EntersPrepared) => {
                entry.prepared = true;
            }
            (
                ProposedEvent::ZoneMove { .. },
                ReplacementEffect::EntersTappedUnless(EntryUnless::Pay(cost)),
            ) => {
                pending.entry_payment = Some(Box::new(cost.clone()));
            }
            (ProposedEvent::ZoneMove { entry, .. }, ReplacementEffect::EntersTapped { .. }) => {
                entry.tapped = true;
            }
            (ProposedEvent::ZoneMove { entry, .. }, ReplacementEffect::EntersAttacking { .. }) => {
                entry.tapped = true;
                entry.enters_attacking = true;
            }
            (ProposedEvent::ZoneMove { .. }, ReplacementEffect::Riot { .. }) => {
                pending.riot_owed += 1;
            }
            (ProposedEvent::ZoneMove { entry, .. }, ReplacementEffect::EntersUntapped { .. }) => {
                entry.tapped = false;
            }
            (
                ProposedEvent::ZoneMove {
                    object_id, entry, ..
                },
                ReplacementEffect::EntersWithCounters {
                    kind,
                    count,
                    tapped_if,
                    ..
                },
            ) => {
                let source = candidate.source();
                let controller = candidate
                    .effect_controller
                    .or_else(|| {
                        (source != *object_id)
                            .then(|| self.source_controller(source))
                            .flatten()
                    })
                    .unwrap_or_else(|| self.entry_controller(*object_id, entry));
                let frame = entry.replacement_frame(controller, source);
                // Only the entering object's own replacement reads its prospective choice.
                let asker = match &entry.chosen {
                    Some(chosen)
                        if source == *object_id && candidate.effect_controller.is_none() =>
                    {
                        Asker::Entering(source, chosen)
                    }
                    _ => Asker::Frame(&frame),
                };
                let amount = self.effect_value_in(count, &frame, None, asker);
                if let Some(condition) = tapped_if {
                    entry.tapped |= self.entry_condition(
                        Some(condition),
                        *object_id,
                        entry,
                        controller,
                        source,
                    );
                }
                entry.counters.change(*kind, amount.max(0));
            }
            (ProposedEvent::Draw { .. }, ReplacementEffect::DrawInstead { effects, .. })
            | (ProposedEvent::Connive { .. }, ReplacementEffect::ConniveInstead { effects, .. }) => {
                let source = candidate.source();
                let controller = self.source_controller(source).unwrap_or(PlayerId(0));
                let mut frame = EffectFrame::new(controller, effects.clone());
                frame.bind_source(Some(source), Some(source));
                if let ProposedEvent::Connive { conniver, .. } = pending.event {
                    frame.remember_exact(conniver);
                }
                frame.applied_replacements = Some(Box::new(pending.applied.clone()));
                pending.suppressed = true;
                pending.instead = Some(Box::new(frame));
            }
            _ => {}
        }
    }

    fn commit_proposed_event(
        &mut self,
        event: &ProposedEvent,
        appearance: Option<LatestAppearance>,
        shown_printing: Option<CardDefId>,
        lki: Option<PermanentLki>,
        followups: &mut Vec<ProposedEvent>,
    ) -> EventResult {
        let mut result = EventResult::default();
        result.committed = match *event {
            ProposedEvent::Damage {
                source,
                target,
                amount,
                combat,
            } => {
                return self.commit_damage(source, target, amount, combat);
            }
            ProposedEvent::PlayerCounterChange {
                player,
                kind,
                delta,
                by,
            } => {
                let changed = self.state.change_player_counters(player, kind, delta);
                if let Some(by) = by.filter(|_| changed && delta > 0) {
                    self.emit(GameEvent::PlayerCountersPut {
                        player,
                        kind,
                        count: delta,
                        by,
                    });
                }
                changed
            }
            ProposedEvent::LifeChange { player, delta, .. } => {
                result.life_delta = self.commit_life_change(player, delta);
                result.life_delta != 0
            }
            ProposedEvent::CreateTokens { .. } => unreachable!("creation owns an entry batch"),
            ProposedEvent::Destroy { .. } | ProposedEvent::Sacrifice { .. } => {
                unreachable!("normalized before replacement")
            }
            ProposedEvent::CounterChange {
                target,
                kind,
                delta,
                by,
                provenance,
            } => self.commit_counter_change(target, kind, delta, by, provenance.training),
            ProposedEvent::ZoneMove {
                from,
                to,
                ref entry,
                ..
            } => {
                if from == Some(to) {
                    debug_assert!(to == ZoneType::Library && entry.shuffle_library.is_some());
                    return EventResult {
                        committed: true,
                        ..Default::default()
                    };
                }
                let Some(appearance) = appearance else {
                    debug_assert!(false, "zone move must be validated before commit");
                    return EventResult::default();
                };
                return EventResult::from_transition(self.commit_zone_move(
                    appearance,
                    to,
                    entry.for_zone(to),
                    shown_printing,
                    lki,
                    followups,
                ));
            }
            ProposedEvent::Draw { player, draw_step } => {
                return EventResult::from_transition(self.commit_draw(player, draw_step));
            }
            ProposedEvent::Connive { .. } => true,
            ProposedEvent::Mill { .. } => unreachable!("mill expands into graveyard moves"),
        };
        result
    }

    fn commit_counter_change(
        &mut self,
        target: ObjectId,
        kind: CounterKind,
        delta: i32,
        by: Option<PlayerId>,
        training: bool,
    ) -> bool {
        let Ok(permanent_id) = self.lookup_current_permanent(target) else {
            return false;
        };
        let Some(total) = self.change_counter_total(permanent_id, kind, delta) else {
            return false;
        };
        if let Some(by) = by.filter(|_| delta > 0) {
            self.emit_counters_put(permanent_id, kind, delta, total, by, training);
        }
        true
    }

    /// Record counters put during entry or by an effect before matching triggers (CR 122.6).
    pub(crate) fn emit_counters_put(
        &mut self,
        permanent: PermanentId,
        kind: CounterKind,
        count: i32,
        total: i32,
        by: PlayerId,
        training: bool,
    ) {
        if self.layer_view(permanent).is_creature() {
            use PlayerHistoryFact::{CountersPutOnCreatures, PlusOneCountersPutOnCreatures};
            let plus_one = kind == CounterKind::PlusOnePlusOne;
            let facts = [CountersPutOnCreatures, PlusOneCountersPutOnCreatures];
            let history = self
                .state
                .record_players(by, &facts[..1 + usize::from(plus_one)]);
            history.counters_put_on_creatures += count.unsigned_abs();
            if plus_one {
                history.plus_one_counters_put_on_creatures += count.unsigned_abs();
            }
        }
        let mut first_this_turn = false;
        if let Some(object) = self.permanent_object(permanent) {
            first_this_turn = self
                .state
                .turn
                .counters_put_entries(object)
                .next()
                .is_none();
            self.state.record_counter_put(object, by, kind);
        }
        self.emit(GameEvent::CountersPut {
            permanent,
            kind,
            count,
            total,
            by,
            trained: training && kind == CounterKind::PlusOnePlusOne,
            first_this_turn,
        });
    }

    /// The live permanent an Aura or Equipment is attached to (CR 303.4).
    fn attached_host(&self, attachment: ObjectId) -> Option<ObjectId> {
        let attached = self.state.permanent_of(attachment)?;
        let host = self.state.permanents[attached]
            .as_ref()?
            .attached_object()?;
        let host_id = self.state.permanent_of(host)?;
        (!self.is_phased_out(attached) && !self.is_phased_out(host_id)).then_some(host)
    }

    /// Remove up to `amount` `kind` counters from a current permanent and
    /// return how many were removed.
    pub(super) fn remove_counters_up_to(
        &mut self,
        object: ObjectId,
        kind: CounterKind,
        amount: i32,
    ) -> i32 {
        let Ok(permanent_id) = self.lookup_current_permanent(object) else {
            return 0;
        };
        let before = self.state.permanents[permanent_id]
            .as_ref()
            .map_or(0, |permanent| permanent.counter_count(kind));
        let after = self
            .change_counter_total(permanent_id, kind, -amount.max(0))
            .unwrap_or(before);
        before - after
    }

    /// Change `kind` counters on a permanent by `delta` and return the new
    /// total, recording a removal that leaves none (CR 702.63a).
    pub(crate) fn change_counter_total(
        &mut self,
        permanent_id: PermanentId,
        kind: CounterKind,
        delta: i32,
    ) -> Option<i32> {
        let total = self.state.change_counters(permanent_id, kind, delta)?;
        if delta < 0 && total == 0 {
            self.emit(GameEvent::LastCounterRemoved {
                permanent: permanent_id,
                kind,
            });
        }
        Some(total)
    }

    pub(crate) fn change_counters(
        &mut self,
        permanent_id: PermanentId,
        kind: CounterKind,
        delta: i32,
    ) -> bool {
        let Some(target) = self.permanent_object(permanent_id) else {
            return false;
        };
        self.apply_immediate_event(ProposedEvent::CounterChange {
            provenance: CounterProvenance::new(EventCause::Effect),
            target,
            kind,
            delta,
            by: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::state::ability::DamageKind;
    use std::collections::{BTreeMap, BTreeSet};

    use crate::{
        flow::{event::GameEvent, game::Game},
        state::{
            ability::Actor,
            game_object::{ObjectId, PlayerId},
            player::PlayerConfig,
            zone::ZoneType,
        },
    };

    use super::{
        CandidateEffect, CounterKind, CounterProvenance, DamageRecipient, DamageSource,
        DamageTransform, Decision, EventBatch, EventBinding, EventCause, ProposedDamageTarget,
        ProposedEvent, ReplacementCandidate, ReplacementEffect, ZoneEntry,
    };

    fn game_with_ogre() -> (Game, crate::state::game_object::PermanentId) {
        let deck = BTreeMap::from([("Gray Ogre".to_string(), 16), ("Mountain".to_string(), 24)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck),
                PlayerConfig::new("p1", BTreeMap::from([("Mountain".to_string(), 40)])),
            ],
            614_900,
            false,
        );
        let permanent = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .expect("scenario ogre");
        (game, permanent)
    }

    fn enter_opponents_ogre(game: &mut Game, owner: PlayerId, controller: PlayerId) -> ObjectId {
        let ogre = game
            .library_from_top(owner)
            .find(|&object| game.state[object].name == "Gray Ogre")
            .unwrap();
        game.move_object_with_entry(
            game.latest_appearance(ogre).unwrap(),
            ZoneType::Battlefield,
            ZoneEntry {
                controller: Some(controller),
                ..Default::default()
            },
        )
        .unwrap()
        .arrival
        .id()
    }

    #[test]
    fn simultaneous_token_and_card_entries_block_once_per_attacker_and_per_entrant() {
        use super::TokenSource;
        use crate::{
            flow::{
                combat::{AttackTarget, CombatState},
                turn::PhaseKind,
            },
            state::{
                ability::{Ability, Effect, TriggerCondition, TriggerSubject},
                game_object::Target,
                predicate::CardPredicate,
            },
        };

        let (mut game, attacker) = game_with_ogre();
        let owner = PlayerId(0);
        let defender = PlayerId(1);
        let card = game
            .state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .iter()
            .copied()
            .find(|&object| game.state[object].name == "Gray Ogre")
            .unwrap();
        let object = game.permanent_object(attacker).unwrap();
        game.state[object].abilities = [None, Some(CardPredicate::creature())]
            .into_iter()
            .map(|by| Ability::Triggered {
                condition: TriggerCondition::BecomesBlocked {
                    subject: TriggerSubject::This,
                    by,
                },
                intervening_if: None,
                program: vec![Effect::gain_life(1)].into(),
            })
            .collect();
        game.state.turn.current_phase = PhaseKind::Combat as usize;
        game.state.turn.current_step = 2;
        game.state.turn.turn_based_actions_complete = true;
        game.state.permanents[attacker].as_mut().unwrap().attacking = true;
        game.state.combat = Some(Box::new(CombatState {
            attack_targets: vec![(attacker, Some(AttackTarget::Player(defender)))],
            ..Default::default()
        }));

        let entry = ZoneEntry {
            blocked_attacker: Some(object),
            controller: Some(defender),
            ..Default::default()
        };
        let miss = game.zone_move_proposal(object, ZoneType::Graveyard, ZoneEntry::default());
        let card_move = game.zone_move_proposal(card, ZoneType::Battlefield, entry.clone());
        let create = ProposedEvent::CreateTokens {
            definition: Box::new(TokenSource::Registered {
                key: "token.soldier".into(),
                base_pt: None,
            }),
            controller: defender,
            count: 2,
            added: None,
            entry,
        };

        for events in [[miss.clone(), card_move.clone()], [card_move.clone(), miss]] {
            let mut branch = game.clone();
            let batch = branch.event_batch(EventBinding::None, events);
            branch.complete_immediate_batch(batch);
            assert!(branch.state.pending_triggers.is_empty());
            assert!(branch
                .state
                .combat
                .as_ref()
                .unwrap()
                .orphaned_blockers
                .is_empty());
        }

        let batch = game.event_batch(EventBinding::None, [create, card_move]);
        let results = game.complete_immediate_batch(batch);
        let entrants: Vec<_> = results
            .iter()
            .flat_map(|result| result.arrivals())
            .map(|object| game.lookup_current_permanent(object).unwrap())
            .collect();
        assert_eq!(entrants.len(), 3);
        let combat = game.state.combat.as_ref().unwrap();
        assert_eq!(combat.attacker_to_blockers[&attacker], entrants);
        let triggers: Vec<_> = game
            .state
            .pending_triggers
            .iter()
            .map(|trigger| (trigger.ability_index, trigger.context.unwrap()))
            .collect();
        let mut expected = vec![(0, Target::Permanent(attacker))];
        expected.extend(entrants.into_iter().map(|id| (1, Target::Permanent(id))));
        assert_eq!(triggers, expected);
    }

    #[test]
    fn zone_move_records_both_v16_identity_projections_from_one_object() {
        let (mut game, permanent) = game_with_ogre();
        let old = game.permanent_object(permanent).unwrap();
        let object = game.move_object(old, ZoneType::Hand);
        let proposal = game.zone_move_proposal(object, ZoneType::Exile, ZoneEntry::default());
        let value = serde_json::to_value(&proposal).unwrap();
        assert_eq!(value["ZoneMove"]["card"], serde_json::json!(object.slot()));
        assert_eq!(
            value["ZoneMove"]["object"],
            serde_json::json!({"entity": object.slot(), "incarnation": object.generation()})
        );
        let mut zones = crate::state::zone::ZoneManager::default();
        let entering = zones.allocate();
        let proposal = ProposedEvent::ZoneMove {
            object_id: entering,
            from: None,
            to: ZoneType::Battlefield,
            entry: ZoneEntry::default(),
        };
        assert!(serde_json::to_value(&proposal).unwrap()["ZoneMove"]["object"].is_null());
    }

    #[test]
    fn zone_move_result_separates_battlefield_lki_from_arrival() {
        let (mut game, permanent) = game_with_ogre();
        let battlefield = game.permanent_object(permanent).unwrap();
        let move_to_graveyard =
            game.zone_move_proposal(battlefield, ZoneType::Graveyard, ZoneEntry::default());
        let batch = game.event_batch(
            EventBinding::None,
            [move_to_graveyard.clone(), move_to_graveyard],
        );
        let results = game.complete_immediate_batch(batch);
        let departed = results[0].departed().unwrap();
        let arrival = results[0].arrivals().next().unwrap();
        assert_eq!(departed.id(), battlefield);
        let lki = departed.lki(&game).unwrap();
        assert_eq!(lki.permanent, permanent);
        assert_ne!(arrival, battlefield);
        assert_eq!(game.state.zones.zone_of(arrival), Some(ZoneType::Graveyard));
        assert!(game.latest_appearance(battlefield).is_none());
        assert!(!results[1].committed);
        assert!(results[1].transition.is_none());
    }

    #[test]
    fn zone_move_result_has_no_departure_for_first_zone_entry_or_refused_move() {
        let (mut game, _) = game_with_ogre();
        let token = game
            .prepare_token("token.spirit", PlayerId(0), None)
            .unwrap();
        let entry = game.zone_move_proposal(token, ZoneType::Hand, ZoneEntry::default());
        let batch = game.event_batch(EventBinding::None, [entry]);
        let results = game.complete_immediate_batch(batch);
        assert!(results[0].committed);
        assert!(results[0].departed().is_none());
        assert_eq!(results[0].arrivals().next(), Some(token));

        let exile = game.zone_move_proposal(token, ZoneType::Exile, ZoneEntry::default());
        let batch = game.event_batch(EventBinding::None, [exile]);
        let results = game.complete_immediate_batch(batch);
        assert!(!results[0].committed);
        assert!(results[0].transition.is_none());
        assert_eq!(game.state.zones.zone_of(token), Some(ZoneType::Hand));
    }

    #[test]
    fn counter_cause_survives_replacement_and_controls_effect_only_applicability() {
        use crate::state::card::ReplacementEffect;
        use crate::state::predicate::CardPredicate;
        for cause in [EventCause::Effect, EventCause::Cost, EventCause::TurnAction] {
            for modified in [false, true] {
                let (mut game, target) = game_with_ogre();
                for (effects_only, multiplier, additional) in [(true, 2, 0), (false, 1, 1)] {
                    if !effects_only && !modified {
                        continue;
                    }
                    let source = game
                        .scenario_force_battlefield(PlayerId(0), "Mountain", true)
                        .unwrap();
                    let object = game.state.permanents[source].as_ref().unwrap().object;
                    game.state[object].replacement_effects =
                        vec![ReplacementEffect::ModifyCounters {
                            controlled_by: managym_state::ability::Actor::You,
                            effects_only,
                            kind: None,
                            predicate: CardPredicate::default(),
                            multiplier,
                            additional,
                            who: crate::state::ability::Actor::AnyPlayer,
                        }];
                }
                let mut batch = game.event_batch(
                    EventBinding::None,
                    [ProposedEvent::CounterChange {
                        target: game.permanent_object(target).unwrap(),
                        kind: CounterKind::Loyalty,
                        delta: 1,
                        by: Some(PlayerId(0)),
                        provenance: CounterProvenance::new(cause),
                    }],
                );
                while let super::BatchProgress::Decision(decision) =
                    game.advance_event_batch(&mut batch, None)
                {
                    let super::Decision::OrderReplacement { candidates, .. } = *decision else {
                        panic!("expected a replacement choice")
                    };
                    // Apply the unconditional +1 first when both are initially
                    // eligible. For costs/turn actions it is initially the only
                    // replacement; its result then admits the effect-only one.
                    let candidate = candidates
                        .iter()
                        .find(|candidate| {
                            matches!(
                                candidate.effect,
                                CandidateEffect::Declared(ReplacementEffect::ModifyCounters {
                                    effects_only: false,
                                    ..
                                })
                            )
                        })
                        .unwrap();
                    game.choose_replacement(&mut batch, candidate);
                }
                let expected = if modified {
                    4
                } else if cause == EventCause::Effect {
                    2
                } else {
                    1
                };
                assert_eq!(
                    game.state.permanents[target]
                        .as_ref()
                        .unwrap()
                        .counter_count(CounterKind::Loyalty),
                    expected
                );
                let ProposedEvent::CounterChange { provenance, .. } = batch.events[0].event else {
                    panic!("counter event")
                };
                assert_eq!(
                    provenance.cause, cause,
                    "replacement never rewrites cost/turn ownership"
                );
                assert_eq!(provenance.replaced, modified || cause == EventCause::Effect);
            }
        }
    }

    #[test]
    fn counter_replacement_who_scopes_to_the_player_putting_the_counters() {
        use crate::state::ability::Actor;
        use crate::state::card::ReplacementEffect;
        use crate::state::predicate::CardPredicate;
        for (by, expected) in [(PlayerId(0), 2), (PlayerId(1), 1)] {
            let (mut game, target) = game_with_ogre();
            let source = game
                .scenario_force_battlefield(PlayerId(0), "Mountain", true)
                .unwrap();
            let object = game.state.permanents[source].as_ref().unwrap().object;
            game.state[object].replacement_effects = vec![ReplacementEffect::ModifyCounters {
                controlled_by: managym_state::ability::Actor::You,
                effects_only: false,
                kind: None,
                predicate: CardPredicate::default(),
                multiplier: 1,
                additional: 1,
                who: Actor::You,
            }];
            let mut batch = game.event_batch(
                EventBinding::None,
                [ProposedEvent::CounterChange {
                    target: game.permanent_object(target).unwrap(),
                    kind: CounterKind::Loyalty,
                    delta: 1,
                    by: Some(by),
                    provenance: CounterProvenance::new(EventCause::Effect),
                }],
            );
            while let super::BatchProgress::Decision(decision) =
                game.advance_event_batch(&mut batch, None)
            {
                let super::Decision::OrderReplacement { candidates, .. } = *decision else {
                    panic!("expected a replacement choice")
                };
                game.choose_replacement(&mut batch, &candidates[0]);
            }
            assert_eq!(
                game.state.permanents[target]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::Loyalty),
                expected,
                "counters put by player {by:?}"
            );
        }
    }

    #[test]
    fn exact_object_refs_gate_counter_destruction_and_zone_commits() {
        let (mut game, permanent) = game_with_ogre();
        let object_id = game.state.permanents[permanent]
            .as_ref()
            .expect("ogre")
            .object;
        let stale = game.permanent_object(permanent).expect("old object");

        let object_id = game.move_object(object_id, ZoneType::Hand);
        let object_id = game.move_object(object_id, ZoneType::Battlefield);
        let current = game.state.live(object_id).expect("new object");
        let current_permanent = game.state.permanent_of(object_id).expect("new permanent");

        assert!(!game.apply_immediate_event(ProposedEvent::CounterChange {
            provenance: CounterProvenance::new(EventCause::Effect),
            target: stale,
            kind: CounterKind::PlusOnePlusOne,
            delta: 2,
            by: None,
        }));
        assert!(!game.apply_immediate_event(ProposedEvent::destroy(stale)));
        assert!(!game.apply_immediate_event(ProposedEvent::ZoneMove {
            object_id: stale,
            from: Some(ZoneType::Battlefield),
            to: ZoneType::Exile,
            entry: ZoneEntry::default(),
        }));
        assert_eq!(game.state.live(object_id), Some(current));
        assert_eq!(
            game.state.permanents[current_permanent]
                .as_ref()
                .expect("current permanent")
                .counter_count(CounterKind::PlusOnePlusOne),
            0
        );

        assert!(game.apply_immediate_event(ProposedEvent::CounterChange {
            provenance: CounterProvenance::new(EventCause::Effect),
            target: current,
            kind: CounterKind::PlusOnePlusOne,
            delta: 2,
            by: None,
        }));
        assert_eq!(
            game.state.permanents[current_permanent]
                .as_ref()
                .expect("current permanent")
                .counter_count(CounterKind::PlusOnePlusOne),
            2
        );
        assert!(game.apply_immediate_event(ProposedEvent::destroy(current)));
        assert_eq!(
            game.state
                .zones
                .successor(current)
                .and_then(|died| game.state.zones.zone_of(died)),
            Some(ZoneType::Graveyard)
        );
        assert!(game.object_lki(current).is_some());
    }

    #[test]
    fn damage_source_and_recipient_whose_agree_with_triggers_on_live_and_departed_sources() {
        use super::{
            CardPredicate, CardType, DamageRecipient, DamageSource, DamageTransform,
            ReplacementEffect,
        };
        use crate::state::ability::{
            Ability, Actor, DamageKind, DamageRecipientFilter, Effect, Per, TriggerCondition,
            TriggerSubject, Whose,
        };

        let you = PlayerId(0);
        let opponent = PlayerId(1);
        let deck = BTreeMap::from([
            ("Gray Ogre".into(), 16),
            ("Lightning Bolt".into(), 8),
            ("Mountain".into(), 16),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            614_903,
            false,
        );
        let watcher = game
            .scenario_force_battlefield(you, "Gray Ogre", true)
            .unwrap();
        let watcher = game.permanent_object(watcher).unwrap();
        let dealer = enter_opponents_ogre(&mut game, you, opponent);

        let bolt = game
            .library_from_top(you)
            .find(|&object| game.state[object].name == "Lightning Bolt")
            .unwrap();
        let bolt = game
            .push_spell_to_stack(
                game.latest_appearance(bolt).unwrap(),
                opponent,
                Default::default(),
                Default::default(),
            )
            .unwrap()
            .id();
        let split = Whose {
            controlled_by: Actor::Opponent,
            owned_by: Actor::You,
        };

        for (source, card_type) in [(dealer, CardType::Creature), (bolt, CardType::Instant)] {
            for departed in [false, true] {
                let mut game = game.clone();
                if departed {
                    let appearance = game.latest_appearance(source).unwrap();
                    let transition = game
                        .move_appearance(appearance, ZoneType::Graveyard)
                        .unwrap();
                    assert_eq!(transition.departed.unwrap().id(), source);
                }
                for (whose, card_type, matches) in [
                    (split, card_type, true),
                    (
                        Whose {
                            owned_by: Actor::Opponent,
                            ..split
                        },
                        card_type,
                        false,
                    ),
                    (
                        Whose {
                            controlled_by: Actor::You,
                            ..split
                        },
                        card_type,
                        false,
                    ),
                    (split, CardType::Land, false),
                ] {
                    let mut game = game.clone();
                    let predicate = CardPredicate {
                        card_type: Some(card_type),
                        ..Default::default()
                    };
                    game.state[watcher].replacement_effects =
                        vec![ReplacementEffect::ModifyDamage {
                            source: DamageSource::matching(whose, predicate.clone()),
                            recipient: DamageRecipient::player(Actor::Opponent),
                            kind: DamageKind::Any,
                            transform: DamageTransform::Double,
                        }];
                    game.state[watcher].abilities = vec![Ability::Triggered {
                        condition: TriggerCondition::DealsDamage {
                            kind: DamageKind::Any,
                            source: TriggerSubject::Matching {
                                whose,
                                predicate: Box::new(predicate),
                                another: false,
                            },
                            to: DamageRecipientFilter::Player(Actor::Opponent),
                            per: Per::Object,
                            min_amount: None,
                        },
                        intervening_if: None,
                        program: vec![Effect::gain_life(1)].into(),
                    }];
                    let life = game.state.players[1].life;
                    assert!(game.apply_immediate_event(ProposedEvent::Damage {
                        source: Some(source),
                        target: ProposedDamageTarget::Player(opponent),
                        combat: false,
                        amount: 1,
                    }));
                    let context = (source, departed, whose, card_type);
                    assert_eq!(
                        life - game.state.players[1].life,
                        if matches { 2 } else { 1 },
                        "{context:?}"
                    );
                    assert_eq!(
                        game.state
                            .pending_triggers
                            .iter()
                            .any(|trigger| trigger.source_object() == Some(watcher)),
                        matches,
                        "{context:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn damage_source_and_recipient_whose_scope_players_and_permanents_independently() {
        use super::{
            CardPredicate, DamageRecipient, DamageSource, DamageTransform, ReplacementEffect,
        };
        use crate::state::ability::{Actor, Whose};
        use ProposedDamageTarget::{Object, Player};

        let (mut game, watcher) = game_with_ogre();
        let you = PlayerId(0);
        let opponent = PlayerId(1);
        let watcher = game.permanent_object(watcher).unwrap();
        let stolen = enter_opponents_ogre(&mut game, you, opponent);
        let opposing = game.create_token("token.soldier", opponent).unwrap();
        let opposing = game.permanent_object(opposing).unwrap();

        let split = Whose {
            controlled_by: Actor::Opponent,
            owned_by: Actor::You,
        };
        for filter in [
            DamageSource::This,
            DamageSource::Attached,
            DamageSource::controlled_by(Actor::You),
            DamageSource::matching(Whose::ANY, CardPredicate::creature()),
        ] {
            assert!(
                !game.damage_source_matches(&filter, you, watcher, None),
                "{filter:?}"
            );
        }
        let cases: [(DamageRecipient, &[(ProposedDamageTarget, bool)]); 4] = [
            (
                DamageRecipient::player(Actor::You),
                &[(Player(you), true), (Object(watcher), false)],
            ),
            (
                DamageRecipient::permanents(split, CardPredicate::creature(), false),
                &[
                    (Object(stolen), true),
                    (Object(opposing), false),
                    (Object(watcher), false),
                    (Player(you), false),
                ],
            ),
            (
                DamageRecipient::permanents(
                    Whose::owned_by(Actor::You),
                    CardPredicate::creature(),
                    true,
                ),
                &[(Object(watcher), false), (Object(stolen), true)],
            ),
            (
                DamageRecipient::player_or_permanents(
                    Actor::You,
                    split,
                    CardPredicate::creature(),
                    false,
                ),
                &[
                    (Player(you), true),
                    (Player(opponent), false),
                    (Object(stolen), true),
                ],
            ),
        ];
        for (recipient, targets) in cases {
            for &(target, matches) in targets {
                let mut game = game.clone();
                game.state.events.clear();
                game.state[watcher].replacement_effects = vec![ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(),
                    recipient: recipient.clone(),
                    kind: DamageKind::Any,
                    transform: DamageTransform::Double,
                }];
                assert!(game.apply_immediate_event(ProposedEvent::Damage {
                    source: None,
                    target,
                    combat: false,
                    amount: 1,
                }));
                let amount = game.state.events.iter().find_map(|event| match event {
                    GameEvent::DamageDealt { amount, .. } => Some(*amount),
                    _ => None,
                });
                assert_eq!(
                    amount,
                    Some(if matches { 2 } else { 1 }),
                    "{recipient:?} on {target:?}"
                );
            }
        }
    }

    #[test]
    fn life_change_result_uses_the_applied_difference_at_the_storage_limit() {
        let (mut game, _) = game_with_ogre();
        let player = PlayerId(0);
        *game.state.life_mut(player).unwrap() = i32::MAX - 1;
        let batch = game.event_batch(
            EventBinding::None,
            [ProposedEvent::LifeChange {
                lifelink: None,
                player,
                delta: 3,
            }],
        );
        let results = game.complete_immediate_batch(batch);
        assert_eq!(game.state.players[0].life, i32::MAX);
        assert_eq!(results[0].life_delta, 1);
    }

    #[test]
    fn entry_matching_scope_uses_prospective_control_ownership_and_source_perspective() {
        use super::{CardPredicate, EntryCopyScope, EntryScope, ReplacementEffect};
        use crate::state::ability::{Actor, Condition, ObjectSelector, Whose};

        let (game, source) = game_with_ogre();
        let you = PlayerId(0);
        let opponent = PlayerId(1);
        let source = game.permanent_object(source).unwrap();
        let whose = Whose {
            controlled_by: Actor::Opponent,
            owned_by: Actor::You,
        };
        let controlled_creatures =
            ObjectSelector::each_you_control(CardPredicate::creature()).count();
        for replacement in [
            ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::matching(whose, CardPredicate::default()),
                kind: CounterKind::PlusOnePlusOne,
                count: controlled_creatures.clone(),
                condition: Some(Condition::at_least(controlled_creatures, 1)),
            },
            ReplacementEffect::EntersAsCopy {
                tapped: false,
                on: EntryCopyScope::matching(whose, CardPredicate::default()),
                exceptions: vec![],
                additional_counters: None,
                copied_counters: false,
                then: Vec::new(),
            },
        ] {
            let copies = matches!(replacement, ReplacementEffect::EntersAsCopy { .. });
            for (owner, controller, applies) in [
                (you, opponent, true),
                (opponent, opponent, false),
                (you, you, false),
            ] {
                let mut game = game.clone();
                game.state[source].replacement_effects = vec![replacement.clone()];
                let entrant = game
                    .library_from_top(owner)
                    .find(|&object| game.state[object].name == "Mountain")
                    .unwrap();
                let entry = game.zone_move_proposal(
                    entrant,
                    ZoneType::Battlefield,
                    ZoneEntry {
                        controller: Some(controller),
                        ..Default::default()
                    },
                );
                let batch = game.event_batch(EventBinding::None, [entry]);
                let result = &game.complete_immediate_batch(batch)[0];
                let id = game
                    .lookup_current_permanent(result.arrivals().next().unwrap())
                    .unwrap();
                let permanent = game.state.permanents[id].as_ref().unwrap();
                assert_eq!(permanent.controller, controller);
                assert_eq!(
                    game.characteristics(id).name == "Gray Ogre",
                    applies && copies
                );
                assert_eq!(
                    permanent.counter_count(CounterKind::PlusOnePlusOne),
                    i32::from(applies && !copies)
                );
            }
        }
    }

    #[test]
    fn entry_and_other_replacement_choices_share_apnap_order() {
        use super::{BatchProgress, Decision, ReplacementEffect};
        use crate::state::ability::Actor;

        let (mut game, permanent) = game_with_ogre();
        let active = game.active_player();
        let other = game.next_player(active);
        let source = game.permanent_object(permanent).unwrap();
        game.state[source].replacement_effects = [1, 2]
            .map(|additional| ReplacementEffect::ModifyLifeGain {
                who: Actor::AnyPlayer,
                multiplier: 1,
                additional,
            })
            .to_vec();

        for entry_player in [active, other] {
            let mut game = game.clone();
            let life_player = game.next_player(entry_player);
            let entrant = game.library_from_top(life_player).next().unwrap();
            game.state[entrant].replacement_effects = vec![ReplacementEffect::enters_tapped(); 2];
            let entry = game.zone_move_proposal(
                entrant,
                ZoneType::Battlefield,
                ZoneEntry {
                    controller: Some(entry_player),
                    ..Default::default()
                },
            );
            let gain = ProposedEvent::LifeChange {
                lifelink: None,
                player: life_player,
                delta: 1,
            };
            let events = if entry_player == active {
                [gain, entry]
            } else {
                [entry, gain]
            };
            let mut batch = game.event_batch(EventBinding::None, events);
            for (chooser, member) in [(active, 1), (other, 0)] {
                let BatchProgress::Decision(decision) = game.advance_event_batch(&mut batch, None)
                else {
                    panic!("expected competing replacements");
                };
                let Decision::OrderReplacement { player, candidates } = *decision else {
                    panic!("expected the member's replacement order");
                };
                assert_eq!(player, chooser);
                assert_eq!(batch.cursor, member);
                game.choose_replacement(&mut batch, &candidates[0]);
            }
            assert!(matches!(
                game.advance_event_batch(&mut batch, None),
                BatchProgress::Complete { .. }
            ));
        }
    }

    #[test]
    fn meld_and_replacement_choices_share_apnap_order() {
        use super::{Decision, EntryFace, ReplacementEffect};
        use crate::{
            cards::content_pack::default_content_pack,
            flow::decision::EffectFrame,
            state::{
                ability::{Actor, Whose},
                predicate::CardPredicate,
            },
        };

        const FIRST: &str = "Vanille, Cheerful l'Cie";
        const SECOND: &str = "Fang, Fearless l'Cie";
        let deck = BTreeMap::from([
            (FIRST.into(), 1),
            (SECOND.into(), 1),
            ("Gray Ogre".into(), 18),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            614_901,
            true,
        );
        game.keep_opening_hands();
        let active = game.active_player();
        let other = game.next_player(active);
        let mut exile = |name| {
            let object = game.state.players[other.0]
                .deck
                .iter()
                .map(|&card| game.state.object_of(card))
                .find(|&object| game.state[object].name == name)
                .unwrap();
            game.move_object(object, ZoneType::Exile)
        };
        let first = exile(FIRST);
        let second = exile(SECOND);
        let primary = game.state.card_of(first).unwrap();
        let partner = game.state.card_of(second).unwrap();
        let result = default_content_pack()
            .definition_id("Ragnarok, Divine Deliverance")
            .unwrap();
        let melded = game
            .move_object_with_entry(
                game.latest_appearance(first).unwrap(),
                ZoneType::Battlefield,
                ZoneEntry {
                    face: EntryFace::Melded { partner, result },
                    ..Default::default()
                },
            )
            .unwrap()
            .arrival
            .into_id();
        let mut direct = game.clone();
        let split = direct
            .move_appearance(direct.latest_appearance(melded).unwrap(), ZoneType::Exile)
            .unwrap();
        assert_eq!(split.departed.unwrap().id(), melded);
        assert_eq!(split.arrival.id(), direct.state.object_of(primary));
        let separated = split.meld_arrival.unwrap();
        assert_eq!(separated.id(), direct.state.object_of(partner));
        assert_eq!(
            direct.state.zones.zone_of(separated.id()),
            Some(ZoneType::Exile)
        );

        let ogre = game
            .scenario_force_battlefield(active, "Gray Ogre", true)
            .unwrap();
        let creature = game.permanent_object(ogre).unwrap();
        game.state[creature].replacement_effects = vec![
            ReplacementEffect::ExileIfWouldDie {
                whose: Whose::controlled_by(Actor::You),
                predicate: CardPredicate::creature(),
                then: Vec::new(),
                linked: false,
                gain_life: 0,
            };
            2
        ];
        let mut frame = EffectFrame::new(active, vec![]);
        frame.batch = Some(game.event_batch(
            EventBinding::Destroyed,
            [melded, creature].map(|target| ProposedEvent::destroy(target)),
        ));
        game.run_frame(frame);
        game.tick().unwrap();

        let suspended = game.state.suspended_decision.as_ref().unwrap();
        assert!(matches!(
            &suspended.decision,
            Decision::OrderReplacement { player, candidates }
                if *player == active && candidates.len() == 2
        ));
        assert_eq!(game.action_space().unwrap().player, Some(active));
        game.step(0).unwrap();

        let suspended = game.state.suspended_decision.as_ref().unwrap();
        assert!(matches!(
            &suspended.decision,
            Decision::OrderMeldedCards { player, cards }
                if *player == other && *cards == [primary, partner]
        ));
        assert_eq!(game.action_space().unwrap().player, Some(other));
        for object in [melded, creature] {
            assert_eq!(
                game.state.zones.zone_of(object),
                Some(ZoneType::Battlefield)
            );
        }
        game.step(1).unwrap();

        assert_eq!(
            game.state
                .zones
                .zone_of(game.state.zones.successor(creature).unwrap()),
            Some(ZoneType::Exile)
        );
        assert_eq!(
            game.state
                .zones
                .zone_objects(ZoneType::Graveyard, other)
                .to_vec(),
            [game.state.object_of(primary), game.state.object_of(partner)]
        );
    }

    #[test]
    fn protection_prevents_damage_from_a_departed_changeling() {
        let controller = PlayerId(0);
        let opponent = PlayerId(1);
        let mut game = Game::new(
            vec![
                PlayerConfig::new(
                    "p0",
                    BTreeMap::from([
                        ("Gray Ogre".into(), 1),
                        ("Taurean Mauler".into(), 1),
                        ("Mountain".into(), 38),
                    ]),
                ),
                PlayerConfig::new(
                    "p1",
                    BTreeMap::from([
                        ("Katilda, Dawnhart Martyr".into(), 1),
                        ("Plains".into(), 39),
                    ]),
                ),
            ],
            614_902,
            false,
        );
        let katilda = game
            .scenario_force_battlefield(opponent, "Katilda, Dawnhart Martyr", true)
            .unwrap();
        let target = game.permanent_object(katilda).unwrap();
        for (name, expected_damage) in [("Taurean Mauler", 0), ("Gray Ogre", 1)] {
            let permanent = game
                .scenario_force_battlefield(controller, name, true)
                .unwrap();
            let source = game.permanent_object(permanent).unwrap();
            assert!(game.apply_immediate_event(ProposedEvent::destroy(source)));
            game.apply_immediate_event(ProposedEvent::Damage {
                source: Some(source),
                target: ProposedDamageTarget::Object(target),
                combat: false,
                amount: 1,
            });
            assert_eq!(
                game.state.permanents[katilda].as_ref().unwrap().damage,
                expected_damage,
                "{name}"
            );
        }
    }

    #[test]
    fn coverage_attributes_granted_protection_to_akromas_memorial() {
        assert_protection_coverage("Akroma's Memorial", Some("Gray Ogre"));
    }

    #[test]
    fn coverage_attributes_player_protection_to_absolute_virtues_static() {
        assert_protection_coverage("Absolute Virtue", None);
    }

    fn assert_protection_coverage(grantor: &str, protected_creature: Option<&str>) {
        use crate::flow::ability_coverage::{AbilityKind, CoverageKey};

        let deck = BTreeMap::from([
            (grantor.into(), 4),
            ("Gray Ogre".into(), 4),
            ("Forest".into(), 32),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            614_902,
            true,
        );
        let protected = PlayerId(0);
        let mut permanent = |player, name: &str| {
            let id = game.scenario_force_battlefield(player, name, true).unwrap();
            game.permanent_object(id).unwrap()
        };
        let grantor = permanent(protected, grantor);
        let source = permanent(PlayerId(1), "Gray Ogre");
        let target = protected_creature.map_or(ProposedDamageTarget::Player(protected), |name| {
            ProposedDamageTarget::Object(permanent(protected, name))
        });
        game.ability_coverage = Some(Box::default());
        assert!(!game.apply_immediate_event(ProposedEvent::Damage {
            source: Some(source),
            target,
            combat: false,
            amount: 1,
        }));
        let key = CoverageKey(game.state[grantor].definition_id, AbilityKind::Static, 1);
        let counts = &game.ability_coverage.as_ref().unwrap().counts;
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[&key].applied, 1);
    }

    #[test]
    fn temporary_damage_replacement_on_both_endpoints_applies_once() {
        use super::{
            DamageRecipient, DamageSource, DamageTransform, Modification, ReplacementEffect,
        };
        use crate::state::effect::{Affected, EffectDuration};

        let (mut game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        game.state.permanents[ogre]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::PlusOnePlusOne, 2);
        for modification in [
            Modification::LoseAllAbilities,
            Modification::replacement(ReplacementEffect::ModifyDamage {
                source: DamageSource::This,
                recipient: DamageRecipient::This,
                kind: DamageKind::Any,
                transform: DamageTransform::Double,
            }),
        ] {
            game.apply_continuous(
                None,
                PlayerId(0),
                [Affected::Object(object)],
                modification,
                EffectDuration::EndOfTurn,
            );
        }
        assert!(game.apply_immediate_event(ProposedEvent::Damage {
            source: Some(object),
            target: ProposedDamageTarget::Object(object),
            combat: false,
            amount: 1,
        }));
        assert_eq!(game.live_permanent(ogre).damage, 2);
        game.end_turn_modifiers();
        assert!(!game.state.effects.has_replacement());
    }

    fn damage_test_game(cards: &[&str]) -> Game {
        let mut deck: BTreeMap<_, _> = cards.iter().map(|&name| (name.into(), 2)).collect();
        deck.insert("Plains".into(), 40 - 2 * deck.len());
        Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            614_903,
            false,
        )
    }

    fn assert_duplicate_damage_replacements(
        game: &mut Game,
        event: ProposedEvent,
        transform: DamageTransform,
        amount: i32,
        applied: usize,
    ) {
        let candidates = game.collect_replacements(&event, None);
        assert_eq!(candidates.len(), 2);
        assert!(candidates
            .iter()
            .all(|c| c.damage_transform() == Some(&transform)));
        assert_ne!(candidates[0].identity, candidates[1].identity);
        let mut batch = game.event_batch(EventBinding::None, [event]);
        assert!(matches!(
            game.advance_event_batch(&mut batch, None),
            super::BatchProgress::Complete { .. }
        ));
        let expected: Vec<_> = candidates[..applied].iter().map(|c| c.identity).collect();
        assert_eq!(batch.events[0].applied, expected);
        assert!(matches!(
            batch.events[0].event,
            ProposedEvent::Damage { amount: dealt, .. } if dealt == amount
        ));
    }

    #[test]
    fn duplicate_doublers_apply_once_each_even_with_different_filters() {
        use crate::flow::ability_coverage::{AbilityKind, CoverageKey};

        for second in ["Twinflame Tyrant", "Gratuitous Violence"] {
            let mut game = damage_test_game(&["Gray Ogre", "Twinflame Tyrant", second]);
            let attacker = PlayerId(0);
            let source = game
                .scenario_force_battlefield(attacker, "Gray Ogre", true)
                .unwrap();
            let keys = ["Twinflame Tyrant", second].map(|name| {
                let permanent = game
                    .scenario_force_battlefield(attacker, name, true)
                    .unwrap();
                let object = game.permanent_object(permanent).unwrap();
                CoverageKey(
                    game.state[object].definition_id,
                    AbilityKind::Replacement,
                    0,
                )
            });
            game.ability_coverage = Some(Box::default());
            let event = ProposedEvent::Damage {
                source: game.permanent_object(source),
                target: ProposedDamageTarget::Player(PlayerId(1)),
                combat: true,
                amount: 2,
            };
            assert_duplicate_damage_replacements(&mut game, event, DamageTransform::Double, 8, 2);
            let counts = &game.ability_coverage.as_ref().unwrap().counts;
            for key in keys {
                assert_eq!(
                    counts[&key].applied as usize,
                    keys.iter().filter(|&&k| k == key).count()
                );
            }
        }
    }

    #[test]
    fn duplicate_player_damage_records_apply_once_each() {
        use crate::state::effect::{Affected, EffectDuration, Modification};

        let (mut game, ogre) = game_with_ogre();
        let source = game.permanent_object(ogre);
        let defender = PlayerId(1);
        for _ in 0..2 {
            game.apply_continuous(
                source,
                PlayerId(0),
                [Affected::Player(defender)],
                Modification::replacement(ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(),
                    recipient: DamageRecipient::player_or_their_permanents(Actor::You),
                    kind: DamageKind::Any,
                    transform: DamageTransform::Double,
                }),
                EffectDuration::UntilYourNextTurn,
            );
        }
        let event = ProposedEvent::Damage {
            source,
            target: ProposedDamageTarget::Player(defender),
            combat: false,
            amount: 2,
        };
        assert_duplicate_damage_replacements(&mut game, event, DamageTransform::Double, 8, 2);
    }

    #[test]
    fn duplicate_preventions_apply_until_no_damage_remains() {
        let mut game = damage_test_game(&["Daunting Defender", "Gray Ogre"]);
        let defender = game
            .scenario_force_battlefield(PlayerId(0), "Daunting Defender", true)
            .unwrap();
        game.scenario_force_battlefield(PlayerId(0), "Daunting Defender", true)
            .unwrap();
        let source = game
            .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
            .unwrap();
        for (amount, remaining, applied) in [(3, 1, 2), (1, 0, 1)] {
            let event = ProposedEvent::Damage {
                source: game.permanent_object(source),
                target: ProposedDamageTarget::Object(game.permanent_object(defender).unwrap()),
                combat: false,
                amount,
            };
            assert_duplicate_damage_replacements(
                &mut game,
                event,
                DamageTransform::Prevent(1),
                remaining,
                applied,
            );
        }
    }

    fn damage_order_fixture(
        effects: impl IntoIterator<Item = (DamageTransform, DamageRecipient)>,
    ) -> (Game, EventBatch) {
        let (mut game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        game.state[object].replacement_effects = effects
            .into_iter()
            .map(|(transform, recipient)| ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient,
                kind: DamageKind::Any,
                transform,
            })
            .collect();
        let batch = game.event_batch(
            EventBinding::None,
            [ProposedEvent::Damage {
                source: Some(object),
                target: ProposedDamageTarget::Player(PlayerId(0)),
                combat: false,
                amount: 3,
            }],
        );
        (game, batch)
    }

    fn damage_choices(game: &mut Game, batch: &mut EventBatch) -> Vec<ReplacementCandidate> {
        game.member_question(
            0,
            &mut batch.events[0],
            &batch.binding,
            None,
            &[],
            |_, _| true,
        )
        .map_or_else(Vec::new, |q| match q.decision {
            Decision::OrderReplacement { candidates, .. } => candidates,
            other => panic!("unexpected damage question: {other:?}"),
        })
    }

    fn damage_outcomes(mut game: Game, mut batch: EventBatch) -> BTreeSet<i32> {
        let choices = damage_choices(&mut game, &mut batch);
        if choices.is_empty() {
            let ProposedEvent::Damage { amount, .. } = batch.events[0].event else {
                panic!("expected damage");
            };
            return BTreeSet::from([amount]);
        }
        choices
            .iter()
            .flat_map(|choice| {
                let mut branch = game.clone();
                let mut batch = batch.clone();
                branch.choose_replacement(&mut batch, choice);
                damage_outcomes(branch, batch)
            })
            .collect()
    }

    #[test]
    fn folding_keeps_every_distinct_damage_order_outcome() {
        use DamageTransform::{Double, Prevent};

        for (transforms, offered, outcomes) in [
            (
                [Double, Double, DamageTransform::add(1.into())],
                2,
                &[13, 14, 16][..],
            ),
            ([Prevent(1), Prevent(1), Double], 2, &[2, 3, 4]),
            ([Prevent(1), Prevent(2), Double], 3, &[0, 1, 2, 3]),
        ] {
            let (mut game, mut batch) =
                damage_order_fixture(transforms.map(|t| (t, DamageRecipient::any())));
            assert_eq!(damage_choices(&mut game, &mut batch).len(), offered);
            assert_eq!(
                damage_outcomes(game, batch),
                outcomes.iter().copied().collect()
            );
        }
    }

    #[test]
    fn fixed_adds_fold_only_when_equal() {
        use DamageTransform::{Double, Prevent};
        let add = |n: i32| DamageTransform::add(n.into());
        for (transforms, offered, outcomes) in [
            (vec![add(1), add(1)], 0, &[5][..]),
            (vec![add(1), add(2)], 2, &[6]),
            (vec![add(1), add(1), Double], 2, &[8, 9, 10]),
            (vec![add(1), add(1), Prevent(1)], 2, &[4]),
        ] {
            let (mut game, mut batch) = damage_order_fixture(
                transforms
                    .clone()
                    .into_iter()
                    .map(|t| (t, DamageRecipient::any())),
            );
            assert_eq!(damage_choices(&mut game, &mut batch).len(), offered);
            let (game, batch) =
                damage_order_fixture(transforms.into_iter().map(|t| (t, DamageRecipient::any())));
            assert_eq!(
                damage_outcomes(game, batch),
                outcomes.iter().copied().collect()
            );
        }
    }

    /// Every distinct value `read` sees once all replacement orders are
    /// explored, and the largest number of choices offered at the first prompt.
    fn explored_outcomes(
        game: &Game,
        batch: &EventBatch,
        read: &impl Fn(&Game, &ProposedEvent) -> i32,
    ) -> (BTreeSet<i32>, usize) {
        let mut game = game.clone();
        let mut batch = batch.clone();
        let Some(question) = game.member_question(
            0,
            &mut batch.events[0],
            &batch.binding,
            None,
            &[],
            |_, _| true,
        ) else {
            return (BTreeSet::from([read(&game, &batch.events[0].event)]), 0);
        };
        let Decision::OrderReplacement { candidates, .. } = question.decision else {
            panic!("expected a replacement order");
        };
        let mut outcomes = BTreeSet::new();
        for choice in &candidates {
            let mut branch = game.clone();
            let mut batch = batch.clone();
            branch.choose_replacement(&mut batch, choice);
            outcomes.extend(explored_outcomes(&branch, &batch, read).0);
        }
        (outcomes, candidates.len())
    }

    fn life_gain_fixture(effects: &[(i32, i32)]) -> (Game, EventBatch) {
        let (mut game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        game.state[object].replacement_effects = effects
            .iter()
            .map(
                |&(multiplier, additional)| ReplacementEffect::ModifyLifeGain {
                    who: Actor::AnyPlayer,
                    multiplier,
                    additional,
                },
            )
            .collect();
        let batch = game.event_batch(
            EventBinding::None,
            [ProposedEvent::LifeChange {
                lifelink: None,
                player: PlayerId(0),
                delta: 2,
            }],
        );
        (game, batch)
    }

    #[test]
    fn life_gain_folds_equal_modifiers_and_keeps_distinct_orders() {
        let read = |_: &Game, event: &ProposedEvent| match event {
            ProposedEvent::LifeChange { delta, .. } => *delta,
            _ => panic!("expected life change"),
        };
        for (effects, offered, outcomes) in [
            (&[(1, 1), (1, 1)][..], 0, &[4][..]),
            (&[(1, 1), (1, 2)], 2, &[5]),
            (&[(1, 1), (1, 1), (2, 0)], 2, &[6, 7, 8]),
            (&[(2, 0), (2, 0), (1, 1)], 2, &[9, 10, 12]),
        ] {
            let (game, batch) = life_gain_fixture(effects);
            let (found, first) = explored_outcomes(&game, &batch, &read);
            assert_eq!(first, offered, "{effects:?}");
            assert_eq!(found, outcomes.iter().copied().collect(), "{effects:?}");
        }
    }

    fn mill_fixture(
        effects: &[(i32, i32)],
        players: &[PlayerId],
        count: i32,
    ) -> (Game, EventBatch) {
        let (mut game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        game.state[object].replacement_effects = effects
            .iter()
            .map(|&(multiplier, additional)| ReplacementEffect::ModifyMill {
                who: Actor::You,
                multiplier,
                additional,
            })
            .collect();
        let batch = game.event_batch(
            EventBinding::Milled,
            players
                .iter()
                .map(|&player| ProposedEvent::Mill { player, count }),
        );
        (game, batch)
    }

    #[test]
    fn mill_modifiers_fold_equal_copies_and_keep_distinct_orders() {
        let read = |_: &Game, event: &ProposedEvent| match event {
            ProposedEvent::Mill { count, .. } => *count,
            _ => panic!("expected mill"),
        };
        for (effects, offered, outcomes) in [
            (&[(1, 4), (1, 4)][..], 0, &[10][..]),
            (&[(1, 1), (1, 4)], 2, &[7]),
            (&[(1, 4), (1, 4), (2, 0)], 2, &[12, 16, 20]),
            (&[(2, 0), (2, 0), (1, 4)], 2, &[12, 16, 24]),
        ] {
            let (game, batch) = mill_fixture(effects, &[PlayerId(0)], 2);
            let (found, first) = explored_outcomes(&game, &batch, &read);
            assert_eq!(first, offered, "{effects:?}");
            assert_eq!(found, outcomes.iter().copied().collect(), "{effects:?}");
        }
    }

    #[test]
    fn mill_replacements_order_before_graveyard_moves() {
        let graveyard = |game: &Game, player| {
            game.state
                .zones
                .zone_objects(ZoneType::Graveyard, player)
                .len()
        };
        let (game, batch) = mill_fixture(&[(2, 0), (1, 4)], &[PlayerId(0), PlayerId(1)], 2);
        let mut asked = game.clone();
        let mut asked_batch = batch.clone();
        let super::BatchProgress::Decision(decision) =
            asked.advance_event_batch(&mut asked_batch, None)
        else {
            panic!("competing mill modifiers must prompt");
        };
        let Decision::OrderReplacement { player, candidates } = *decision else {
            panic!("expected replacement order");
        };
        assert_eq!(player, PlayerId(0));
        assert_eq!(candidates.len(), 2);
        // No library card is named while any seat's order is pending.
        assert!(asked_batch
            .events
            .iter()
            .all(|pending| matches!(pending.event, ProposedEvent::Mill { .. })));

        let mut milled = BTreeSet::new();
        for choice in &candidates {
            let mut branch = game.clone();
            let mut batch = batch.clone();
            branch.choose_replacement(&mut batch, choice);
            let progress = branch.advance_event_batch(&mut batch, None);
            assert!(matches!(progress, super::BatchProgress::Complete { .. }));
            assert_eq!(graveyard(&branch, PlayerId(1)), 2);
            milled.insert(graveyard(&branch, PlayerId(0)));
        }
        // Only the ogre's controller is modified: (2 + 4) * 2 or 2 * 2 + 4.
        assert_eq!(milled, BTreeSet::from([8, 12]));

        // A zero count proposes nothing; so does an empty library.
        let (_, batch) = mill_fixture(&[(2, 0)], &[PlayerId(0)], 0);
        assert!(batch.events.is_empty());
        let (mut game, _) = mill_fixture(&[(2, 0)], &[PlayerId(0)], 1);
        let library = game.library_top_objects(PlayerId(0), usize::MAX);
        for object in library {
            let _ = game.move_object_with_entry(
                game.latest_appearance(object).unwrap(),
                ZoneType::Graveyard,
                ZoneEntry::default(),
            );
        }
        assert!(game
            .event_batch(
                EventBinding::Milled,
                [ProposedEvent::Mill {
                    player: PlayerId(0),
                    count: 3
                }]
            )
            .events
            .is_empty());
    }

    #[test]
    fn mill_reduced_to_zero_stays_zero() {
        let read = |_: &Game, event: &ProposedEvent| match event {
            ProposedEvent::Mill { count, .. } => *count,
            _ => panic!("expected mill"),
        };
        // CR 614.7: a mill replaced down to nothing cannot be revived by +4.
        let (game, batch) = mill_fixture(&[(0, 0), (1, 4)], &[PlayerId(0)], 2);
        let (found, _) = explored_outcomes(&game, &batch, &read);
        assert_eq!(found, BTreeSet::from([0]));
        // A negative adjustment clamps to zero, which then ends the mill.
        let (game, batch) = mill_fixture(&[(1, -2), (1, 4)], &[PlayerId(0)], 2);
        let (found, _) = explored_outcomes(&game, &batch, &read);
        assert_eq!(found, BTreeSet::from([0, 4]));
        let (game, batch) = mill_fixture(&[(1, -5)], &[PlayerId(0)], 2);
        let (found, _) = explored_outcomes(&game, &batch, &read);
        assert_eq!(found, BTreeSet::from([0]));
    }

    fn token_fixture(effects: Vec<ReplacementEffect>) -> (Game, EventBatch) {
        let (mut game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        game.state[object].replacement_effects = effects;
        let batch = game.event_batch(
            EventBinding::None,
            [ProposedEvent::CreateTokens {
                definition: Box::new(super::TokenSource::Registered {
                    key: "token.soldier".into(),
                    base_pt: None,
                }),
                controller: PlayerId(0),
                count: 1,
                added: None,
                entry: ZoneEntry::default(),
            }],
        );
        (game, batch)
    }

    #[test]
    fn token_multipliers_fold_equal_and_keep_non_commuting_adds() {
        use crate::state::predicate::CardPredicate;
        let multiply = |multiplier| ReplacementEffect::MultiplyTokens {
            controlled_by: Actor::You,
            multiplier,
        };
        let add = || ReplacementEffect::AddTokens {
            predicate: CardPredicate::default(),
            token: "token.soldier".into(),
            count: 1,
        };
        // Tokens in the batch: the created count plus every added one.
        let read = |_: &Game, event: &ProposedEvent| match event {
            ProposedEvent::CreateTokens { count, added, .. } => {
                count
                    + added
                        .iter()
                        .flat_map(|a| a.iter())
                        .map(|(_, n)| n)
                        .sum::<i32>()
            }
            _ => panic!("expected token creation"),
        };
        for (effects, offered, outcomes) in [
            (vec![multiply(2), multiply(2)], 0, &[4][..]),
            (vec![multiply(2), multiply(3)], 2, &[6]),
            (vec![multiply(2), multiply(2), add()], 2, &[5, 6, 8]),
        ] {
            let (game, batch) = token_fixture(effects);
            let (found, first) = explored_outcomes(&game, &batch, &read);
            assert_eq!(first, offered);
            assert_eq!(found, outcomes.iter().copied().collect());
        }
    }

    fn counter_fixture(cause: EventCause, effects: &[(bool, i32, i32)]) -> (Game, EventBatch) {
        use crate::state::predicate::CardPredicate;
        let (mut game, ogre) = game_with_ogre();
        let source = game
            .scenario_force_battlefield(PlayerId(0), "Mountain", true)
            .unwrap();
        let object = game.state.permanents[source].as_ref().unwrap().object;
        game.state[object].replacement_effects = effects
            .iter()
            .map(
                |&(effects_only, multiplier, additional)| ReplacementEffect::ModifyCounters {
                    controlled_by: managym_state::ability::Actor::You,
                    effects_only,
                    kind: None,
                    predicate: CardPredicate::default(),
                    multiplier,
                    additional,
                    who: Actor::AnyPlayer,
                },
            )
            .collect();
        let batch = game.event_batch(
            EventBinding::None,
            [ProposedEvent::CounterChange {
                target: game.permanent_object(ogre).unwrap(),
                kind: CounterKind::Loyalty,
                delta: 2,
                by: Some(PlayerId(0)),
                provenance: CounterProvenance::new(cause),
            }],
        );
        (game, batch)
    }

    #[test]
    fn counter_modifiers_fold_equal_copies_and_rerun_effects_only_each_round() {
        let read = |_: &Game, event: &ProposedEvent| match event {
            ProposedEvent::CounterChange { delta, .. } => *delta,
            _ => panic!("expected counter change"),
        };
        for (cause, effects, offered, outcomes) in [
            (
                EventCause::Cost,
                &[(false, 1, 1), (false, 1, 1)][..],
                0,
                &[4][..],
            ),
            (EventCause::Effect, &[(false, 2, 0), (true, 2, 0)], 0, &[8]),
            (
                EventCause::Effect,
                &[(false, 1, 1), (false, 1, 1), (true, 2, 0)],
                2,
                &[6, 7, 8],
            ),
            // One copy applies unprompted, then the effects-only doubler joins the offer.
            (
                EventCause::Cost,
                &[(false, 1, 1), (false, 1, 1), (true, 2, 0)],
                2,
                &[7, 8],
            ),
        ] {
            let (game, batch) = counter_fixture(cause, effects);
            let (found, first) = explored_outcomes(&game, &batch, &read);
            assert_eq!(first, offered, "{cause:?} {effects:?}");
            assert_eq!(
                found,
                outcomes.iter().copied().collect(),
                "{cause:?} {effects:?}"
            );
        }
    }

    fn folded_len(
        event: &ProposedEvent,
        object: ObjectId,
        effects: Vec<ReplacementEffect>,
    ) -> usize {
        let mut candidates: Vec<_> = effects
            .into_iter()
            .enumerate()
            .map(|(i, e)| ReplacementCandidate::printed(object, i, e))
            .collect();
        super::fold_duplicate_candidates(event, &mut candidates);
        candidates.len()
    }

    #[test]
    fn battlefield_entry_counter_modifiers_fold_by_kind_only_when_several_kinds() {
        use crate::state::predicate::CardPredicate;
        let (game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        let modify = |kind| ReplacementEffect::ModifyCounters {
            controlled_by: managym_state::ability::Actor::You,
            effects_only: false,
            kind,
            predicate: CardPredicate::default(),
            multiplier: 1,
            additional: 1,
            who: Actor::AnyPlayer,
        };
        let entering = |kinds: &[CounterKind]| {
            let mut entry = ZoneEntry::default();
            for kind in kinds {
                entry.counters.change(*kind, 1);
            }
            ProposedEvent::ZoneMove {
                object_id: object,
                from: None,
                to: ZoneType::Battlefield,
                entry,
            }
        };
        let single = entering(&[CounterKind::PlusOnePlusOne]);
        let several = entering(&[CounterKind::PlusOnePlusOne, CounterKind::Shield]);
        let plus = Some(CounterKind::PlusOnePlusOne);
        // One kind: a wildcard and a +1/+1 modifier touch the same counters.
        assert_eq!(
            folded_len(&single, object, vec![modify(None), modify(plus)]),
            1
        );
        // Several kinds: they touch different subsets and stay distinct.
        assert_eq!(
            folded_len(&several, object, vec![modify(None), modify(plus)]),
            2
        );
        assert_eq!(
            folded_len(&several, object, vec![modify(plus), modify(plus)]),
            1
        );
    }

    #[test]
    fn dynamic_damage_add_never_folds() {
        let property = || {
            DamageTransform::add(crate::state::ability::EffectValue::Property {
                of: Box::new(crate::state::ability::ObjectSelector::This),
                property: crate::state::ability::ObjectProperty::Power,
                aggregate: crate::state::ability::Aggregate::Sum,
            })
        };
        let (mut game, mut batch) =
            damage_order_fixture([property(), property()].map(|t| (t, DamageRecipient::any())));
        assert_eq!(damage_choices(&mut game, &mut batch).len(), 2);
    }

    #[test]
    fn unapplied_redirect_blocks_fixed_adds_with_distinct_recipients() {
        let player_only = || DamageRecipient::player(Actor::You);
        let (mut game, mut batch) = damage_order_fixture([
            (DamageTransform::add(1.into()), player_only()),
            (DamageTransform::add(1.into()), DamageRecipient::any()),
            (DamageTransform::RedirectToSource, DamageRecipient::any()),
        ]);
        assert_eq!(damage_choices(&mut game, &mut batch).len(), 3);
    }

    #[test]
    fn token_multipliers_fold_beside_replacement_of_creation() {
        use crate::state::predicate::CardPredicate;
        let (game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        let (_, batch) = token_fixture(vec![]);
        let event = batch.events[0].event.clone();
        let multiply = || ReplacementEffect::MultiplyTokens {
            controlled_by: Actor::You,
            multiplier: 2,
        };
        let replace = ReplacementEffect::ReplaceTokenCreation {
            predicate: CardPredicate::default(),
            with: crate::state::card::TokenReplacement::Token("token.soldier".into()),
            optional: false,
        };
        assert_eq!(
            folded_len(&event, object, vec![multiply(), multiply(), replace]),
            2
        );
    }

    #[test]
    fn unapplied_redirect_keeps_doublers_with_different_recipients_available() {
        let player_only = || DamageRecipient::player(Actor::You);
        let (mut game, mut batch) = damage_order_fixture([
            (DamageTransform::Double, player_only()),
            (DamageTransform::Double, DamageRecipient::any()),
            (DamageTransform::add(1.into()), player_only()),
            (DamageTransform::RedirectToSource, DamageRecipient::any()),
        ]);
        assert_eq!(damage_choices(&mut game, &mut batch).len(), 4);
        // Only the broad Double followed by Add and the redirect can deal 7.
        assert_eq!(
            damage_outcomes(game, batch),
            BTreeSet::from([6, 7, 8, 12, 13, 14, 16])
        );
    }

    #[test]
    fn applied_redirect_no_longer_blocks_folding() {
        let (mut game, mut batch) = damage_order_fixture(
            [
                DamageTransform::Double,
                DamageTransform::Double,
                DamageTransform::RedirectToSource,
            ]
            .map(|t| (t, DamageRecipient::any())),
        );
        let choices = damage_choices(&mut game, &mut batch);
        assert_eq!(choices.len(), 3);
        let redirect = choices
            .iter()
            .find(|c| c.identity.definition_index == 2)
            .unwrap();
        game.choose_replacement(&mut batch, redirect);
        // The redirect still matches its new target but is already applied.
        assert!(damage_choices(&mut game, &mut batch).is_empty());
        assert_eq!(batch.events[0].applied.len(), 3);
        assert_eq!(damage_outcomes(game, batch), BTreeSet::from([12]));
    }

    #[test]
    fn prevent_all_folds_object_protection_and_printed_prevention() {
        for (defender, attacker) in [
            ("Gray Ogre", "Bloodtithe Harvester"),
            ("Chameleon Colossus", "Diregraf Ghoul"),
            ("Fog Bank", "Diregraf Ghoul"),
            ("Fog Bank", "Fog Bank"),
        ] {
            let mut game = damage_test_game(&["Akroma's Memorial", defender, attacker]);
            game.scenario_force_battlefield(PlayerId(0), "Akroma's Memorial", true)
                .unwrap();
            let defender = game
                .scenario_force_battlefield(PlayerId(0), defender, true)
                .unwrap();
            let attacker = game
                .scenario_force_battlefield(PlayerId(1), attacker, true)
                .unwrap();
            let event = ProposedEvent::Damage {
                source: game.permanent_object(attacker),
                target: ProposedDamageTarget::Object(game.permanent_object(defender).unwrap()),
                combat: true,
                amount: 2,
            };
            assert_duplicate_damage_replacements(
                &mut game,
                event,
                DamageTransform::PreventAll,
                0,
                1,
            );
            assert_eq!(game.live_permanent(defender).damage, 0);
        }
    }

    #[test]
    fn prevent_all_folds_overlapping_player_protection_records() {
        use crate::state::card::{SourceQuality, StaticAbility};
        use crate::state::effect::{Affected, EffectDuration, Modification};

        let (mut game, ogre) = game_with_ogre();
        let defender = PlayerId(1);
        for _ in 0..2 {
            game.apply_continuous(
                None,
                defender,
                [Affected::Player(defender)],
                Modification::GrantStatic(Box::new(StaticAbility::Protection(
                    SourceQuality::Everything,
                ))),
                EffectDuration::UntilYourNextTurn,
            );
        }
        let event = ProposedEvent::Damage {
            source: game.permanent_object(ogre),
            target: ProposedDamageTarget::Player(defender),
            combat: false,
            amount: 2,
        };
        assert_duplicate_damage_replacements(&mut game, event, DamageTransform::PreventAll, 0, 1);
        assert_eq!(game.state.players[defender.0].life, 20);
    }

    #[test]
    fn prevent_all_keeps_the_choice_to_spend_a_shield_counter() {
        use super::{BatchProgress, Decision};

        let mut game =
            damage_test_game(&["Akroma's Memorial", "Gray Ogre", "Bloodtithe Harvester"]);
        let defender = PlayerId(0);
        game.scenario_force_battlefield(defender, "Akroma's Memorial", true)
            .unwrap();
        let ogre = game
            .scenario_force_battlefield(defender, "Gray Ogre", true)
            .unwrap();
        let harvester = game
            .scenario_force_battlefield(PlayerId(1), "Bloodtithe Harvester", true)
            .unwrap();
        game.change_counters(ogre, CounterKind::Shield, 1);
        let event = ProposedEvent::Damage {
            source: game.permanent_object(harvester),
            target: ProposedDamageTarget::Object(game.permanent_object(ogre).unwrap()),
            combat: true,
            amount: 2,
        };
        let mut batch = game.event_batch(EventBinding::None, [event]);
        let BatchProgress::Decision(decision) = game.advance_event_batch(&mut batch, None) else {
            panic!("expected a choice between protection and the shield counter");
        };
        let Decision::OrderReplacement { player, candidates } = *decision else {
            panic!("expected replacement order");
        };
        assert_eq!(player, defender);
        let [protection, shield] = candidates.as_slice() else {
            panic!("expected one protection and one shield");
        };
        assert_eq!(
            protection.damage_transform(),
            Some(&DamageTransform::PreventAll)
        );
        assert!(shield
            .effect
            .declared()
            .is_some_and(|e| e.removes_shield_counter()));
        for (choice, remaining_shields) in [(protection, 1), (shield, 0)] {
            let mut branch = game.clone();
            let mut batch = batch.clone();
            branch.choose_replacement(&mut batch, choice);
            assert!(matches!(
                branch.advance_event_batch(&mut batch, None),
                BatchProgress::Complete { .. }
            ));
            assert_eq!(batch.events[0].applied, [choice.identity]);
            let ogre = branch.live_permanent(ogre);
            assert_eq!(ogre.damage, 0);
            assert_eq!(ogre.counter_count(CounterKind::Shield), remaining_shields);
        }
    }

    #[test]
    fn fog_bank_prevents_only_combat_damage_at_its_own_endpoints() {
        use super::BatchProgress;
        let deck = BTreeMap::from([("Fog Bank".into(), 20), ("Twinflame Tyrant".into(), 20)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            614901,
            false,
        );
        let fog = game
            .scenario_force_battlefield(PlayerId(1), "Fog Bank", true)
            .unwrap();
        game.state.permanents[fog]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::PlusOnePlusOne, 1);
        let power = game.characteristics(fog).pt().0;
        assert_eq!(power, 1);
        let cat = game
            .create_token("token.cat_1_1_w_lifelink", PlayerId(0))
            .unwrap();
        let other = game
            .create_token("token.cat_1_1_w_lifelink", PlayerId(1))
            .unwrap();
        let damage = |source, target, combat, amount| ProposedEvent::Damage {
            source: Some(source),
            target: ProposedDamageTarget::Object(target),
            combat,
            amount,
        };
        for (source, target, combat, amount, expected) in [
            (fog, cat, true, power, 0),
            (cat, fog, true, 1, 0),
            (fog, cat, false, power, 1),
            (cat, fog, false, 1, 1),
            (cat, other, true, 1, 1),
        ] {
            let mut branch = game.clone();
            branch.apply_immediate_event(damage(
                game.permanent_object(source).unwrap(),
                game.permanent_object(target).unwrap(),
                combat,
                amount,
            ));
            assert_eq!(
                branch.state.permanents[target].as_ref().unwrap().damage,
                expected
            );
            assert_eq!(
                branch.state.players[0].life,
                20 + if source == cat { expected } else { 0 }
            );
        }

        let tyrant = game
            .scenario_force_battlefield(PlayerId(0), "Twinflame Tyrant", true)
            .unwrap();
        let fog_object = game.permanent_object(fog).unwrap();
        let tyrant_object = game.permanent_object(tyrant).unwrap();
        let proposal = damage(game.permanent_object(cat).unwrap(), fog_object, true, 1);
        let mut batch = game.event_batch(EventBinding::None, [proposal.clone()]);
        let BatchProgress::Decision(decision) = game.advance_event_batch(&mut batch, None) else {
            panic!("competing prevention and doubling")
        };
        let super::Decision::OrderReplacement { player, candidates } = *decision else {
            panic!("replacement order expected")
        };
        assert_eq!(player, PlayerId(1));
        assert_eq!(candidates.len(), 2);
        assert_eq!(batch.events[0].event, proposal);
        assert!(batch.events[0].applied.is_empty());
        let fog_effect = candidates
            .iter()
            .find(|c| c.source() == fog_object)
            .unwrap();
        let double = candidates
            .iter()
            .find(|c| c.source() == tyrant_object)
            .unwrap();
        for (choice, intermediate, identities) in [
            (fog_effect, 0, vec![fog_effect.identity]),
            (double, 2, vec![double.identity, fog_effect.identity]),
        ] {
            let mut branch = game.clone();
            let mut pending = batch.clone();
            branch.choose_replacement(&mut pending, choice);
            assert!(
                matches!(pending.events[0].event, ProposedEvent::Damage { amount, .. } if amount == intermediate)
            );
            assert_eq!(pending.events[0].applied, [choice.identity]);
            let BatchProgress::Complete { followups, .. } =
                branch.advance_event_batch(&mut pending, None)
            else {
                panic!("replacement order must complete")
            };
            assert!(followups.is_empty());
            assert_eq!(pending.events[0].applied, identities);
            assert!(matches!(
                pending.events[0].event,
                ProposedEvent::Damage { amount: 0, .. }
            ));
            assert_eq!(branch.state.permanents[fog].as_ref().unwrap().damage, 0);
            assert_eq!(branch.state.players[0].life, 20);
        }
    }

    #[test]
    fn pridemate_triggers_once_per_lifelink_source_in_a_damage_batch() {
        use super::ProposedDamageTarget;
        let player = PlayerId(0);
        let deck = BTreeMap::from([("Ajani's Pridemate".into(), 20), ("Plains".into(), 20)]);
        for distinct in [false, true] {
            let mut game = Game::new(
                vec![
                    PlayerConfig::new("p0", deck.clone()),
                    PlayerConfig::new("p1", deck.clone()),
                ],
                614900,
                false,
            );
            let mate = game
                .scenario_force_battlefield(player, "Ajani's Pridemate", true)
                .unwrap();
            let mate_object = game.permanent_object(mate).unwrap();
            let mut cat = |owner| {
                let id = game
                    .create_token("token.cat_1_1_w_lifelink", owner)
                    .unwrap();
                game.permanent_object(id).unwrap()
            };
            let first = cat(player);
            let second = if distinct { cat(player) } else { first };
            let blocker = cat(PlayerId(1));
            game.state.events.clear();
            let damage = |source, target, amount| ProposedEvent::Damage {
                source: Some(source),
                target,
                amount,
                combat: true,
            };
            let batch = game.event_batch(
                EventBinding::None,
                [
                    damage(first, ProposedDamageTarget::Object(blocker), 2),
                    damage(second, ProposedDamageTarget::Player(PlayerId(1)), 3),
                ],
            );
            game.complete_immediate_batch(batch);
            let gains: Vec<_> = game
                .state
                .events
                .iter()
                .filter_map(|event| match event {
                    GameEvent::LifeChanged {
                        player: PlayerId(0),
                        old,
                        new,
                        ..
                    } if new > old => Some(new - old),
                    _ => None,
                })
                .collect();
            assert_eq!(gains, if distinct { vec![2, 3] } else { vec![5] });
            assert_eq!(game.state.players[0].life, 25);
            let triggers = &game.state.pending_triggers;
            assert_eq!(triggers.len(), gains.len());
            assert!(triggers
                .iter()
                .all(|trigger| trigger.source_object() == Some(mate_object)));
            if distinct {
                let first = triggers[0].id;
                assert!(game.flush_triggers().is_some());
                game.choose_trigger(player, first).unwrap();
            }
            assert!(game.flush_triggers().is_none());
            for _ in &gains {
                game.resolve_top_of_stack();
            }
            let size = 2 + gains.len() as i32;
            assert_eq!(game.characteristics(mate).pt(), (size, size));
        }
    }

    #[test]
    fn direct_life_change_commits_once_and_emits_the_legacy_fact() {
        let (mut game, _) = game_with_ogre();
        game.state.events.clear();

        assert!(game.apply_immediate_event(ProposedEvent::LifeChange {
            lifelink: None,
            player: PlayerId(0),
            delta: -3,
        }));

        assert_eq!(game.state.players[0].life, 17);
        assert_eq!(
            game.state.events,
            vec![GameEvent::LifeChanged {
                player: PlayerId(0),
                old: 20,
                new: 17,
                gain_ordinal: 0,
            }]
        );
    }

    #[test]
    fn sacrifice_delve_checks_each_permanent_against_the_functioning_sources() {
        use crate::state::{
            ability::{Actor, Whose},
            card::{GraveyardMover, ReplacementEffect, ReplacementZone},
            effect::{Affected, EffectDuration, Modification},
            predicate::CardPredicate,
        };

        let payer = PlayerId(0);
        let (mut game, ogre) = game_with_ogre();
        let mountain = game
            .scenario_force_battlefield(payer, "Mountain", true)
            .unwrap();
        let source = game
            .scenario_force_battlefield(PlayerId(1), "Mountain", true)
            .unwrap();
        let object = game.permanent_object(source).unwrap();
        game.state[object].replacement_effects = vec![ReplacementEffect::ExileIfWouldDie {
            whose: Whose::controlled_by(Actor::Opponent),
            predicate: CardPredicate::creature(),
            then: Vec::new(),
            linked: false,
            gain_life: 0,
        }];
        let arrivals = |game: &Game| [ogre, mountain].map(game.sacrifice_feeds_graveyard(payer));
        assert_eq!(arrivals(&game), [false, true]);

        game.apply_continuous(
            None,
            PlayerId(1),
            [Affected::Object(object)],
            Modification::LoseAllAbilities,
            EffectDuration::EndOfTurn,
        );
        assert_eq!(arrivals(&game), [true, true]);

        let emblem = game.create_emblem("emblem.chandra_torch_of_defiance", PlayerId(1));
        game.state[emblem].replacement_effects = vec![ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::all_cards(CardPredicate::creature()),
            to: ReplacementZone::Exile,
            counter: None,
        }];
        assert_eq!(arrivals(&game), [false, true]);
        game.state.permanents[mountain]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::Finality, 1);
        assert_eq!(arrivals(&game), [false, false]);
    }

    #[test]
    fn creature_replacements_distinguish_owner_and_controller_even_after_departure() {
        use super::{CardPredicate, ReplacementEffect};
        use crate::state::ability::{
            Actor::{AnyPlayer, Opponent, You},
            Whose,
        };

        let (mut game, ogre) = game_with_ogre();
        let owner = PlayerId(0);
        let controller = PlayerId(1);
        game.commit_control_change(ogre, controller, None, None);
        let target = game.permanent_object(ogre).unwrap();
        let watcher = game
            .scenario_force_battlefield(owner, "Mountain", true)
            .unwrap();
        let source = game.permanent_object(watcher).unwrap();
        let connive = ProposedEvent::Connive {
            conniver: target,
            controller,
        };
        for (owned_by, controlled_by, applies) in [
            (AnyPlayer, AnyPlayer, true),
            (You, AnyPlayer, true),
            (Opponent, AnyPlayer, false),
            (AnyPlayer, Opponent, true),
            (AnyPlayer, You, false),
            (You, Opponent, true),
            (Opponent, Opponent, false),
            (You, You, false),
        ] {
            let whose = Whose {
                owned_by,
                controlled_by,
            };
            let mut branch = game.clone();
            branch.state[source].replacement_effects = vec![
                ReplacementEffect::ExileIfWouldDie {
                    whose,
                    predicate: CardPredicate::creature(),
                    then: vec![],
                    linked: false,
                    gain_life: 0,
                },
                ReplacementEffect::ConniveInstead {
                    whose,
                    predicate: CardPredicate::creature(),
                    effects: vec![],
                },
            ];
            let expected = usize::from(applies);
            assert_eq!(
                branch.collect_replacements(&connive, None).len(),
                expected,
                "live conniver with {whose:?}"
            );

            let batch = branch.event_batch(EventBinding::Deaths, [ProposedEvent::destroy(target)]);
            let results = branch.complete_immediate_batch(batch);
            let arrival = results[0].arrivals().next().unwrap();
            let destination = if applies {
                ZoneType::Exile
            } else {
                ZoneType::Graveyard
            };
            assert_eq!(
                branch.state.zones.zone_of(arrival),
                Some(destination),
                "{whose:?}"
            );

            assert_eq!(
                branch.collect_replacements(&connive, None).len(),
                expected,
                "departed conniver with {whose:?}"
            );
        }
    }

    #[test]
    fn death_to_exile_effects_and_finality_share_replacement_pipeline() {
        use super::{BatchProgress, Decision};
        use crate::state::{
            ability::{Actor, Whose},
            card::ReplacementEffect,
            effect::{Affected, EffectDuration, Modification},
            predicate::CardPredicate,
        };

        // Single finality counter auto-applies through collect_replacements and exiles.
        let (mut game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        game.state.permanents[ogre]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::Finality, 1);
        let batch = game.event_batch(EventBinding::Deaths, [ProposedEvent::destroy(object)]);
        assert!(
            matches!(
                batch.events[0].event,
                ProposedEvent::ZoneMove {
                    to: ZoneType::Graveyard,
                    ..
                }
            ),
            "normalize_proposal leaves death replacement to collect_replacements"
        );
        let results = game.complete_immediate_batch(batch);
        let exiled = results[0].arrivals().next().unwrap();
        assert_eq!(game.state.zones.zone_of(exiled), Some(ZoneType::Exile));

        // A temporary death replacement and a printed replacement compete (CR 616.1).
        let (mut game, ogre) = game_with_ogre();
        let object = game.permanent_object(ogre).unwrap();
        game.apply_continuous(
            None,
            PlayerId(1),
            [Affected::Object(object)],
            Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
            EffectDuration::EndOfTurn,
        );
        let watcher = game
            .scenario_force_battlefield(PlayerId(1), "Mountain", true)
            .unwrap();
        let watcher_object = game.permanent_object(watcher).unwrap();
        game.state[watcher_object].replacement_effects = vec![ReplacementEffect::ExileIfWouldDie {
            whose: Whose::controlled_by(Actor::Opponent),
            predicate: CardPredicate::creature(),
            then: Vec::new(),
            linked: false,
            gain_life: 0,
        }];
        let mut batch = game.event_batch(EventBinding::Deaths, [ProposedEvent::destroy(object)]);
        let BatchProgress::Decision(decision) = game.advance_event_batch(&mut batch, None) else {
            panic!("competing death-to-exile replacements should ask OrderReplacement")
        };
        let Decision::OrderReplacement { candidates, .. } = *decision else {
            panic!("expected OrderReplacement")
        };
        assert_eq!(candidates.len(), 2);
        for candidate in &candidates {
            let mut branch = game.clone();
            let mut pending = batch.clone();
            branch.choose_replacement(&mut pending, candidate);
            let BatchProgress::Complete { results, .. } =
                branch.advance_event_batch(&mut pending, None)
            else {
                panic!("choosing one exile replacement completes the move")
            };
            let arrival = results[0].arrivals().next().unwrap();
            assert_eq!(branch.state.zones.zone_of(arrival), Some(ZoneType::Exile));
        }
    }

    #[test]
    fn token_replacement_matches_added_tokens_and_keeps_a_non_matching_primary() {
        use super::TokenSource;
        use crate::state::{
            card::{CardType, ReplacementEffect},
            predicate::CardPredicate,
        };

        let (mut game, _) = game_with_ogre();
        let source = game
            .scenario_force_battlefield(PlayerId(0), "Mountain", true)
            .unwrap();
        let source_object = game.permanent_object(source).unwrap();
        game.state[source_object].replacement_effects =
            vec![ReplacementEffect::ReplaceTokenCreation {
                with: crate::state::card::TokenReplacement::Token("token.frog".into()),
                optional: false,
                predicate: CardPredicate::card_type(CardType::Artifact),
            }];
        let registered = |key: &str| TokenSource::Registered {
            key: key.into(),
            base_pt: None,
        };
        let batch = game.event_batch(
            EventBinding::None,
            [ProposedEvent::CreateTokens {
                definition: Box::new(registered("token.hero")),
                controller: PlayerId(0),
                count: 1,
                added: Some(Box::new(vec![(registered("token.treasure"), 1)])),
                entry: ZoneEntry::default(),
            }],
        );
        let results = game.complete_immediate_batch(batch);
        let mut names: Vec<_> = results
            .iter()
            .flat_map(|result| result.arrivals())
            .map(|object| game.state[object].name.clone())
            .collect();
        names.sort();
        assert_eq!(names, ["Frog Token", "Hero Token"]);
    }

    #[test]
    fn graveyard_replacements_follow_the_spell_controller_then_the_card_owner() {
        use crate::state::{
            ability::Whose,
            card::{GraveyardMover, ReplacementZone},
            game_object::Target,
            mana::Color,
            permanent::ValueChoice,
            stack_object::TargetAnswers,
        };

        let owner = PlayerId(0);
        let caster = PlayerId(1);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("owner", [("Lightning Bolt".into(), 40)].into()),
                PlayerConfig::new("caster", [("Painter's Servant".into(), 40)].into()),
            ],
            614_901,
            false,
        );
        let painter = game
            .scenario_force_battlefield(caster, "Painter's Servant", true)
            .unwrap();
        game.state.permanents[painter].as_mut().unwrap().chosen =
            Some(ValueChoice::Color(Color::Blue).into());
        let source = game.permanent_object(painter).unwrap();
        let effects = [Actor::AnyPlayer, Actor::You, Actor::Opponent].map(|actor| {
            ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::cards(Whose::controlled_by(actor), Default::default()),
                to: ReplacementZone::Exile,
                counter: None,
            }
        });
        game.state[source].replacement_effects = effects.to_vec();

        let card = game.library_from_top(owner).next().unwrap();
        let hand = game.move_object(card, ZoneType::Hand);
        let spell = game
            .push_spell_to_stack(
                game.latest_appearance(hand).unwrap(),
                caster,
                TargetAnswers {
                    chosen: vec![Target::Player(owner)],
                    clauses: vec![0],
                    ..Default::default()
                },
                Default::default(),
            )
            .unwrap()
            .into_id();

        let mut mover = spell;
        for (chooser, scope) in [(caster, 1), (owner, 2)] {
            let proposal =
                game.zone_move_proposal(mover, ZoneType::Graveyard, ZoneEntry::default());
            let mut batch = game.event_batch(EventBinding::None, [proposal]);
            let super::BatchProgress::Decision(decision) =
                game.advance_event_batch(&mut batch, None)
            else {
                panic!("expected competing graveyard replacements");
            };
            let Decision::OrderReplacement { player, candidates } = *decision else {
                panic!("expected replacement order");
            };
            assert_eq!(player, chooser);
            assert_eq!(
                candidates,
                [0, scope].map(|index| ReplacementCandidate::printed(
                    source,
                    index,
                    effects[index].clone()
                ))
            );
            game.choose_replacement(&mut batch, &candidates[1]);
            let super::BatchProgress::Complete { results, .. } =
                game.advance_event_batch(&mut batch, None)
            else {
                panic!("the chosen replacement should exile the card");
            };
            let exiled = results[0].arrivals().next().unwrap();
            assert_eq!(game.state.zones.zone_of(exiled), Some(ZoneType::Exile));
            mover = game.move_object(exiled, ZoneType::Hand);
        }

        game.move_object(source, ZoneType::Exile);
        assert_eq!(game.spell_controller(mover), None);
        assert_eq!(game.spell_controller(spell), Some(caster));
        let lki = &game.state.spell_lki[&spell];
        assert_eq!(lki.colors, [Color::Red, Color::Blue].into());
        assert_eq!(lki.targets, [Target::Player(owner)]);
    }

    #[test]
    fn graveyard_mover_matching_respects_include_tokens_and_skips_spell_copies() {
        use crate::state::{
            ability::Actor,
            card::{GraveyardMover, ReplacementEffect, ReplacementZone},
            predicate::CardPredicate,
        };

        let (mut game, ogre) = game_with_ogre();
        let ogre_object = game.permanent_object(ogre).unwrap();
        let token = game.create_token("token.saproling", PlayerId(0)).unwrap();
        let token_object = game.permanent_object(token).unwrap();
        let copy_id = game.state.id_gen_mut().next_id();
        let spell_copy = game.create_spell_copy(
            game.state[ogre_object].clone(),
            copy_id,
            PlayerId(0),
            ZoneType::Stack,
        );
        let source = game
            .scenario_force_battlefield(PlayerId(0), "Mountain", true)
            .unwrap();
        let source_object = game.permanent_object(source).unwrap();

        let to_graveyard = |object_id, from| ProposedEvent::ZoneMove {
            object_id,
            from: Some(from),
            to: ZoneType::Graveyard,
            entry: ZoneEntry::default(),
        };

        // Cards-only mover (`include_tokens: false`): matches cards, never tokens or spell copies.
        game.state[source_object].replacement_effects = vec![ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::all_cards(CardPredicate::default()),
            to: ReplacementZone::Exile,
            counter: None,
        }];
        assert_eq!(
            game.collect_replacements(&to_graveyard(ogre_object, ZoneType::Battlefield), None)
                .len(),
            1
        );
        assert!(game
            .collect_replacements(&to_graveyard(token_object, ZoneType::Battlefield), None)
            .is_empty());
        assert!(game
            .collect_replacements(&to_graveyard(spell_copy, ZoneType::Stack), None)
            .is_empty());

        // Card-or-token mover (`include_tokens: true`): matches cards and tokens, never spell copies.
        game.state[source_object].replacement_effects = vec![ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::cards_or_tokens_owned_by(Actor::You),
            to: ReplacementZone::Exile,
            counter: None,
        }];
        assert_eq!(
            game.collect_replacements(&to_graveyard(ogre_object, ZoneType::Battlefield), None)
                .len(),
            1
        );
        assert_eq!(
            game.collect_replacements(&to_graveyard(token_object, ZoneType::Battlefield), None)
                .len(),
            1
        );
        assert!(game
            .collect_replacements(&to_graveyard(spell_copy, ZoneType::Stack), None)
            .is_empty());
    }
}
