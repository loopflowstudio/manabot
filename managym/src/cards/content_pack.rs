//! The world's one immutable card catalog.
//!
//! A [`ContentPack`] maps card names and token and emblem keys to dense [`CardDefId`]s
//! and their [`ObjectDefinition`] rows. A process holds one ([`default_content_pack`]):
//! every card, token and emblem definition in `managym-cards` plus the rules fixtures, in
//! name order, with each double-faced card's back face right after its front and meld results
//! at the end. It also provides the linked set and booster printing indexes.
//! Cards resolve by name; tokens and emblems resolve by their definition keys. Every
//! match, authored setup and search fork runs on it. Its digest and manifest
//! name the world's cards for derived consumers (the world identity, learning
//! catalogs, checkpoints).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
};

#[cfg(test)]
use managym_cards as _;

use super::fixtures;
use super::names::{NameCandidate, NameVocabulary};
#[cfg(any(feature = "python", test))]
use super::tokens::{definition_tokens_unchecked, name_value, TokenKind};
use crate::agent::observation::KeywordData;
use crate::state::{
    ability::{Ability, PaymentCost},
    card::{
        AdditionalCost, CardDefId, CardDefinition, CardSets, EmblemDefinition,
        MeldResultDefinition, ObjectDefinition, PrintedCharacteristics, SpellProfile,
        StaticAbility, TokenDefinition,
    },
    game_object::{
        CopiableValues, Object, ObjectKind, ObjectLki, PlayerId, PublicId, TransformingFaces,
    },
};

pub const CONTENT_PACK_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ContentPackDefinitionManifest {
    pub card_def_id: CardDefId,
    /// The definition's key when assigned.
    /// With the name it identifies the row: two tokens may share a name.
    pub key: Option<String>,
    pub registry_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ContentPackManifest {
    pub schema_version: u32,
    pub content_digest: String,
    pub definitions: Vec<ContentPackDefinitionManifest>,
}

/// What part of the game a catalog row defines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefinitionKind {
    Card,
    BackFace,
    MeldResult,
    Token,
    Emblem,
}

/// A registered definition and the catalog metadata excluded from its digest.
#[derive(Clone)]
pub struct CatalogRow {
    pub definition: ObjectDefinition,
    pub kind: DefinitionKind,
    /// A made-up card for rules tests, in no set file.
    pub fixture: bool,
}

#[derive(Clone)]
pub struct ContentPack {
    pub schema_version: u32,
    sets: CardSets,
    cards_by_name: BTreeMap<String, CardDefId>,
    emblems_by_key: BTreeMap<&'static str, CardDefId>,
    tokens_by_key: BTreeMap<&'static str, CardDefId>,
    rows: Vec<CatalogRow>,
    definition_digests: Vec<OnceLock<blake3::Hash>>,
    names: OnceLock<Arc<NameVocabulary>>,
    digest: OnceLock<String>,
    public_definitions: OnceLock<Vec<serde_json::Value>>,
}

static DEFAULT_CONTENT_PACK: OnceLock<ContentPack> = OnceLock::new();

extern "Rust" {
    fn managym_card_sets() -> CardSets;
}

fn card_sets() -> CardSets {
    // SAFETY: managym-cards supplies this symbol with the same Rust ABI and
    // CardSets type from managym-state. The final binary links that provider.
    unsafe { managym_card_sets() }
}

/// The process-wide catalog every match, authored setup and search fork reads.
pub fn default_content_pack() -> &'static ContentPack {
    DEFAULT_CONTENT_PACK.get_or_init(ContentPack::default)
}

#[cfg(test)]
#[test]
fn state_digest_binds_a_token_when_it_enters_the_game() {
    use crate::PlayerConfig;

    let players = ["hero", "villain"]
        .map(|name| PlayerConfig::new(name, BTreeMap::from([("Mountain".into(), 60)])))
        .to_vec();
    let mut game = crate::Game::new(players, 3, true);
    let mut revised = default_content_pack().clone();
    let token = revised.token_id("token.treasure").unwrap().0 as usize;
    Arc::make_mut(&mut revised.rows[token].definition.printed)
        .activated_abilities
        .clear();
    revised.definition_digests[token].take();
    let original = default_content_pack();
    assert_eq!(
        game.state_digest_over(original),
        game.state_digest_over(&revised)
    );
    game.create_token("token.treasure", PlayerId(0)).unwrap();
    assert_ne!(
        game.state_digest_over(original),
        game.state_digest_over(&revised)
    );
}

/// A catalog program that can request cards from outside the game.
#[cfg(any(feature = "python", test))]
pub(crate) fn accesses_outside_game(id: CardDefId) -> bool {
    static ACCESS: OnceLock<Vec<bool>> = OnceLock::new();
    ACCESS
        .get_or_init(|| {
            let pack = default_content_pack();
            let variant = TokenKind::Variant as u16;
            let learn = (variant, name_value("Effect::Learn"));
            let outside = (variant, name_value("ObjectSelector::OutsideGame"));
            pack.definitions()
                .map(|definition| {
                    definition_tokens_unchecked(definition, pack)
                        .expect("serializable definition")
                        .into_iter()
                        .any(|token| token == learn || token == outside)
                })
                .collect()
        })
        .get(id.0 as usize)
        .copied()
        .unwrap_or(false)
}

/// What the definition can read from the mana on its payment receipt.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpentManaRead {
    Amount,
    Colors,
}

pub(crate) fn spent_mana_read(id: CardDefId) -> Option<SpentManaRead> {
    static READS: OnceLock<Vec<Option<SpentManaRead>>> = OnceLock::new();
    READS
        .get_or_init(|| {
            default_content_pack()
                .definitions()
                .map(|definition| {
                    let json = serde_json::to_string(definition).expect("serializable definition");
                    if json.contains("ColorsSpentToCast")
                        || json.contains("\"ColorsSpent\"")
                        || json.contains(r#""ManaSpentToCast":{"color":"#)
                    {
                        Some(SpentManaRead::Colors)
                    } else if json.contains("ManaSpentToCast") {
                        Some(SpentManaRead::Amount)
                    } else {
                        None
                    }
                })
                .collect()
        })
        .get(id.0 as usize)
        .copied()
        .flatten()
}

/// The printed face used to announce, pay for or stack `object` under `profile`.
/// Reads the front or inset face directly without touching the global catalog
/// unless `profile` selects a back face.
#[inline]
pub(crate) fn spell_face(
    object: &Object,
    profile: SpellProfile,
) -> Option<&Arc<PrintedCharacteristics>> {
    if profile == SpellProfile::BackFace {
        default_content_pack().spell_definition(object, profile)
    } else {
        object.front_or_inset(profile)
    }
}

impl ContentPack {
    /// The keys of cards printed in `set`, including reprints.
    pub fn cards_printed_in(&self, set: &str) -> Option<&'static BTreeSet<&'static str>> {
        (self.sets.cards_printed_in)(set)
    }

    /// The keys of cards that appear in boosters for `set`, including bonus sheets.
    pub fn cards_in_booster(&self, set: &str) -> Option<&'static BTreeSet<&'static str>> {
        (self.sets.cards_in_booster)(set)
    }

    /// The Play Booster table of every collated set, sorted by set code.
    pub fn collations(&self) -> &'static [crate::state::collation::SetCollation] {
        (self.sets.collations)()
    }

    /// The Play Booster table of `set`, when one is checked in.
    pub fn collation(&self, set: &str) -> Option<&'static crate::state::collation::SetCollation> {
        self.collations()
            .iter()
            .find(|collation| collation.set == set)
    }

    /// Sorted printed names, including registered back faces and meld results.
    /// Built once with the catalog; decisions and search forks share the allocation.
    pub fn name_candidates(&self) -> Arc<NameVocabulary> {
        Arc::clone(self.names.get_or_init(|| {
            let mut names = BTreeMap::new();
            let mut artifacts = BTreeSet::new();
            let mut nonlands = BTreeSet::new();
            for (id, row) in self.rows() {
                let nameable = match row.kind {
                    // Retain fixture back faces to preserve recorded name-choice indices.
                    DefinitionKind::BackFace => true,
                    DefinitionKind::Card | DefinitionKind::MeldResult => !row.fixture,
                    DefinitionKind::Token | DefinitionKind::Emblem => false,
                };
                if !nameable {
                    continue;
                }
                let card = &row.definition;
                names.insert(card.name.clone(), Some(id));
                if !row.fixture && card.types.is_artifact() {
                    artifacts.insert(card.name.as_str());
                }
                if !row.fixture && !card.types.is_land() {
                    nonlands.insert(card.name.as_str());
                }
                if let Some(inset) = &card.inset {
                    let face = inset.characteristics();
                    names.entry(face.name.clone()).or_insert(None);
                    if !row.fixture && face.types.is_artifact() {
                        artifacts.insert(face.name.as_str());
                    }
                    if !row.fixture && !face.types.is_land() {
                        nonlands.insert(face.name.as_str());
                    }
                }
            }
            NameVocabulary::with_subsets(
                names
                    .into_iter()
                    .map(|(name, definition)| NameCandidate { name, definition })
                    .collect(),
                &artifacts,
                &nonlands,
            )
        }))
    }

    /// Whether a chosen name has a policy row in this catalog.
    pub(crate) fn catalog_name<'a>(&self, name: &'a str) -> Option<&'a str> {
        self.name_candidates().contains(name).then_some(name)
    }

    /// Representation-neutral fingerprint of the immutable card definitions.
    ///
    /// Sorting by card name keeps benchmark snapshots stable across storage
    /// changes and preserves the contract-v1 digest across W2-179's move to
    /// shared definitions.
    pub fn content_digest(&self) -> String {
        self.digest
            .get_or_init(|| {
                let mut definitions: Vec<_> = self.definitions().collect();
                definitions.sort_by(|left, right| left.name.cmp(&right.name));
                let bytes =
                    serde_json::to_vec(&definitions).expect("card definitions are serializable");
                blake3::hash(&bytes).to_hex().to_string()
            })
            .clone()
    }

    /// Catalog-independent identity for a definition. Back faces and rules
    /// fixtures without an assigned key use their registry name.
    pub(crate) fn stable_key(&self, id: CardDefId) -> Option<&str> {
        self.definition(id).map(|definition| {
            if definition.key.is_empty() {
                definition.registry_name()
            } else {
                definition.key
            }
        })
    }

    /// Fingerprint named or keyed definitions, including both faces of a card.
    /// Shared token display names include every matching definition.
    pub fn definitions_digest_for<'a>(
        &self,
        references: impl IntoIterator<Item = &'a str>,
    ) -> Result<String, &'a str> {
        let mut ids = BTreeSet::new();
        let mut include = |id| {
            let front = self.card_of_face(id);
            ids.insert(front);
            if let Some((back, _)) = self.back_face_row(front) {
                ids.insert(back);
            }
        };
        for reference in references {
            if let Some(id) = self
                .definition_id(reference)
                .or_else(|| self.token_id(reference))
                .or_else(|| self.emblem_id(reference))
            {
                include(id);
                continue;
            }
            let mut matches = self.definition_entries().filter_map(|(id, definition)| {
                ((!definition.key.is_empty() && definition.key == reference)
                    || definition.registry_name() == reference)
                    .then_some(id)
            });
            include(matches.next().ok_or(reference)?);
            matches.for_each(&mut include);
        }
        Ok(self.definitions_digest(&ids))
    }

    /// Fingerprint just these definitions, in key order across catalog builds.
    pub(crate) fn definitions_digest(&self, ids: &BTreeSet<CardDefId>) -> String {
        let mut definitions: Vec<_> = ids
            .iter()
            .map(|&id| {
                let key = self.stable_key(id).expect("registered definition");
                let digest = self.definition_digests[id.0 as usize].get_or_init(|| {
                    let bytes = serde_json::to_vec(&self.rows[id.0 as usize].definition)
                        .expect("card definition is serializable");
                    blake3::hash(&bytes)
                });
                (key, digest)
            })
            .collect();
        definitions.sort_unstable_by_key(|(key, _)| *key);
        let mut digest = blake3::Hasher::new();
        for (key, definition) in definitions {
            digest.update(&(key.len() as u64).to_le_bytes());
            digest.update(key.as_bytes());
            digest.update(definition.as_bytes());
        }
        digest.finalize().to_hex().to_string()
    }

    /// Read-only descriptor for binding derived consumers to the catalog.
    ///
    /// Keys and registry names are used only at the adapter boundary. Runtime
    /// match facts and learning projections continue to carry typed
    /// definition IDs.
    pub fn manifest(&self) -> ContentPackManifest {
        ContentPackManifest {
            schema_version: self.schema_version,
            content_digest: self.content_digest(),
            definitions: self
                .definition_entries()
                .map(|(card_def_id, definition)| ContentPackDefinitionManifest {
                    card_def_id,
                    key: (!definition.key.is_empty()).then(|| definition.key.to_owned()),
                    registry_name: definition.registry_name().into(),
                })
                .collect(),
        }
    }
}

/// A freshly allocated catalog: every current card and token from
/// `managym-cards` and the rules fixtures, in name order (tokens sharing a
/// name follow key order), with meld results registered last.
/// Matches share [`default_content_pack`]; a
/// separate allocation exists to show that match state identity ignores it.
impl Default for ContentPack {
    fn default() -> Self {
        let fixtures = [
            fixtures::crossroads_of_destiny(),
            fixtures::tidal_errand(),
            fixtures::kelp_hollow(),
            fixtures::thornwood_arbor(),
        ];
        let sets = card_sets();
        let mut rows = (sets.cards)()
            .iter()
            .map(Authored::Card)
            .chain(fixtures.iter().map(Authored::Fixture))
            .chain((sets.tokens)().iter().map(Authored::Token))
            .chain((sets.emblems)().iter().map(Authored::Emblem))
            .collect::<Vec<_>>();
        rows.sort_by_key(Authored::sort_key);
        let mut out = Self {
            schema_version: CONTENT_PACK_SCHEMA_VERSION,
            sets,
            cards_by_name: BTreeMap::new(),
            tokens_by_key: BTreeMap::new(),
            emblems_by_key: BTreeMap::new(),
            names: OnceLock::new(),
            digest: OnceLock::new(),
            public_definitions: OnceLock::new(),
            rows: Vec::with_capacity(rows.len()),
            definition_digests: Vec::with_capacity(rows.len()),
        };
        for row in rows {
            match row {
                Authored::Card(card) => out.register_card_faces(card, false),
                Authored::Fixture(card) => out.register_card_faces(card, true),
                Authored::Token(token) => out.register_token(token),
                Authored::Emblem(emblem) => out.register_emblem(emblem),
            }
        }
        for result in (sets.meld_results)() {
            out.register_meld_result(result);
        }
        out
    }
}

/// A definition the default catalog registers, before it is a row.
enum Authored<'a> {
    Card(&'a CardDefinition),
    Fixture(&'a CardDefinition),
    Token(&'a TokenDefinition),
    Emblem(&'a EmblemDefinition),
}

impl<'a> Authored<'a> {
    fn sort_key(&self) -> (&'a str, &'static str) {
        match self {
            Self::Card(card) | Self::Fixture(card) => (&card.name, card.key),
            Self::Token(token) => (&token.name, token.key),
            Self::Emblem(emblem) => (emblem.label, emblem.key),
        }
    }
}

impl ContentPack {
    /// Append `definition`, and then its back face, as the next rows.
    ///
    /// Registration is the catalog's one normalization of a definition: ward
    /// (CR 702.21) is a triggered ability, "Whenever this permanent becomes
    /// the target of a spell or ability an opponent controls, counter it
    /// unless that player pays [cost]", so a set file states ward once as a
    /// keyword and the catalog adds the trigger. Besides the catalog's own
    /// construction, only content-sensitivity tests extend a copy.
    pub fn register_card(&mut self, card: CardDefinition) {
        self.register_card_faces(&card, false);
    }

    pub(super) fn register_card_faces(&mut self, card: &CardDefinition, fixture: bool) {
        self.register(ObjectDefinition::card(card), DefinitionKind::Card, fixture);
        // A double-faced card's back face is its own row, right after its
        // front, so a transformed permanent observes and tokenizes as it.
        if let Some(back_face) = card.back_face.as_deref() {
            self.register(
                ObjectDefinition::face(back_face.clone()),
                DefinitionKind::BackFace,
                fixture,
            );
        }
    }

    pub(super) fn register_meld_result(&mut self, result: MeldResultDefinition) {
        self.register(
            ObjectDefinition {
                key: result.key,
                scryfall_id: Some(result.scryfall_id),
                ..ObjectDefinition::face(result.printed)
            },
            DefinitionKind::MeldResult,
            false,
        );
    }

    /// Append `token`'s object definition as the next row, found by its key.
    pub fn register_token(&mut self, token: &TokenDefinition) {
        self.register(ObjectDefinition::token(token), DefinitionKind::Token, false);
    }

    fn register_emblem(&mut self, emblem: &EmblemDefinition) {
        self.register(
            ObjectDefinition {
                key: emblem.key,
                label: Some(emblem.label),
                scryfall_id: None,
                printed: Arc::new(emblem.printed.clone()),
                kind: ObjectKind::Emblem,
                back_face: None,
            },
            DefinitionKind::Emblem,
            false,
        );
    }

    /// Index card faces by name and tokens and emblems by key.
    fn register(&mut self, mut definition: ObjectDefinition, kind: DefinitionKind, fixture: bool) {
        self.names.take();
        self.digest.take();
        self.public_definitions.take();
        let keyword_triggers: Vec<Ability> = definition
            .statics
            .iter()
            .flat_map(StaticAbility::keyword_triggers)
            .collect();
        if !keyword_triggers.is_empty() {
            Arc::make_mut(&mut definition.printed)
                .abilities
                .extend(keyword_triggers);
        }
        let definition_id = CardDefId(
            self.rows
                .len()
                .try_into()
                .expect("content pack exceeds CardDefId capacity"),
        );
        let (object_kind, keys) = match kind {
            DefinitionKind::Token => (ObjectKind::Token, Some(&mut self.tokens_by_key)),
            DefinitionKind::Emblem => (ObjectKind::Emblem, Some(&mut self.emblems_by_key)),
            DefinitionKind::Card | DefinitionKind::BackFace | DefinitionKind::MeldResult => {
                (ObjectKind::Card, None)
            }
        };
        definition.kind = object_kind;
        if let Some(keys) = keys {
            assert!(
                keys.insert(definition.key, definition_id).is_none(),
                "duplicate object definition {}",
                definition.key
            );
        } else {
            assert!(
                self.cards_by_name
                    .insert(definition.name.clone(), definition_id)
                    .is_none(),
                "duplicate card definition {}",
                definition.name
            );
        }
        self.rows.push(CatalogRow {
            definition,
            kind,
            fixture,
        });
        self.definition_digests.push(OnceLock::new());
    }

    pub(crate) fn back_face_row(&self, front: CardDefId) -> Option<(CardDefId, &ObjectDefinition)> {
        self.definition(front)?.back_face.as_ref()?;
        let back = CardDefId(front.0 + 1);
        Some((back, &self.rows[back.0 as usize].definition))
    }

    /// Both faces of a double-faced card use their registered face rows. A
    /// back face is castable from the front of a modal card or a card with
    /// disturb (CR 702.146a, 712.11); a spell already showing its back face
    /// on the stack is that face.
    pub fn spell_definition<'a>(
        &'a self,
        object: &'a Object,
        profile: SpellProfile,
    ) -> Option<&'a Arc<PrintedCharacteristics>> {
        self.spell_printing(object, profile).map(|(_, face)| face)
    }

    /// An inset shares its card's catalog row. A back face has its own.
    pub(crate) fn spell_printing<'a>(
        &'a self,
        object: &'a Object,
        profile: SpellProfile,
    ) -> Option<(CardDefId, &'a Arc<PrintedCharacteristics>)> {
        if profile == SpellProfile::BackFace {
            if object.is_transformed() {
                return Some((object.definition_id, object.copiable_face()));
            }
            return object
                .casts_back_face()
                .then(|| self.back_face_row(object.definition_id))
                .flatten()
                .map(|(id, row)| (id, &row.printed));
        }
        object
            .front_or_inset(profile)
            .map(|face| (object.definition_id, face))
    }

    /// The printed spell a departed card was cast as, from the base it
    /// retains (`definition`, `printing`): its inset Adventure, Omen or cleaved text, or
    /// its back face. The base already is that spell when it is the back
    /// face itself or a spell copy's own printing.
    pub fn recorded_spell<'a>(
        &'a self,
        definition: CardDefId,
        printing: &'a PrintedCharacteristics,
        profile: SpellProfile,
    ) -> &'a PrintedCharacteristics {
        match profile {
            SpellProfile::Front => printing,
            SpellProfile::Adventure | SpellProfile::Omen | SpellProfile::Cleaved => printing
                .inset_definition(profile)
                .map_or(printing, |spell| &**spell),
            SpellProfile::BackFace => self
                .back_face_row(definition)
                .map_or(printing, |(_, back)| &back.printed),
        }
    }

    /// Iterate every registered definition in catalog order.
    pub fn definitions(&self) -> impl Iterator<Item = &ObjectDefinition> {
        self.rows.iter().map(|row| &row.definition)
    }

    /// Stable `(CardDefId, definition)` pairs for replay, measurement, and
    /// content fingerprinting without inspecting the pack's storage layout.
    pub fn definition_entries(&self) -> impl Iterator<Item = (CardDefId, &ObjectDefinition)> {
        self.rows().map(|(id, row)| (id, &row.definition))
    }

    /// Registered rows in definition ID order.
    pub fn rows(&self) -> impl Iterator<Item = (CardDefId, &CatalogRow)> {
        self.rows
            .iter()
            .enumerate()
            .map(|(index, row)| (CardDefId(index as u32), row))
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The row of the card face, meld result or rules fixture named `name`.
    /// Tokens are not found by name; see [`Self::token_id`].
    pub fn definition_id(&self, name: &str) -> Option<CardDefId> {
        self.cards_by_name.get(name).copied()
    }

    /// The row of the token definition keyed `key` (`token.<name>`).
    pub fn token_id(&self, key: &str) -> Option<CardDefId> {
        self.tokens_by_key.get(key).copied()
    }

    pub fn definition(&self, id: CardDefId) -> Option<&ObjectDefinition> {
        self.row(id).map(|row| &row.definition)
    }

    pub fn row(&self, id: CardDefId) -> Option<&CatalogRow> {
        self.rows.get(id.0 as usize)
    }

    /// The card whose face `id` is: a back face's front, registered just
    /// before it; any other row is its own card.
    pub fn card_of_face(&self, id: CardDefId) -> CardDefId {
        match self.row(id) {
            Some(row) if row.kind == DefinitionKind::BackFace => CardDefId(id.0 - 1),
            _ => id,
        }
    }

    /// Immutable public characteristics reused by every capture of this content
    /// identity. Rules programs stay native and are not reconstructed from text.
    /// Keywords take the observation's object shape (as card and permanent
    /// rows do), not the definition's own list, so the capture contract
    /// (`DECISION_CAPTURE_VERSION`) does not follow the content encoding.
    pub fn public_definition(&self, id: CardDefId) -> Option<&serde_json::Value> {
        self.public_definitions
            .get_or_init(|| {
                self.rows
                    .iter()
                    .map(|row| {
                        let card = &row.definition;
                        let mut public = serde_json::json!({
                            "name": card.registry_name(), "text_box": card.text_box,
                            "mana_cost": card.mana_cost, "types": card.types,
                            "supertypes": card.supertypes, "subtypes": card.subtypes,
                            "keywords": KeywordData::from_keywords(&card.keywords),
                            "power": card.power,
                            "toughness": card.toughness, "kicker": card.optional_cost(),
                            "ward": card.ward().and_then(PaymentCost::mana),
                            "is_token": row.kind == DefinitionKind::Token,
                        });
                        if let Some(loyalty) = card.loyalty {
                            public["printed_loyalty"] = loyalty.into();
                        }
                        // A ward with a life component states it here; the key
                        // is absent when the ward costs no life.
                        if let Some(life) = card.ward().map(PaymentCost::life).filter(|&l| l > 0) {
                            public["ward_life"] = life.into();
                        }
                        // A cost choice other than kicker names itself, so
                        // a reader of `kicked` says "bargained"; the key is
                        // absent on every other definition.
                        if let Some((taken, cost)) = card
                            .kicked_cost()
                            .filter(|cost| !cost.is_kicker())
                            .and_then(AdditionalCost::kicked_words)
                        {
                            public["cast_option"] =
                                serde_json::json!({ "taken": taken, "cost": cost });
                        }
                        public
                    })
                    .collect()
            })
            .get(id.0 as usize)
    }

    /// The token keyed `key` as a prose noun ("Create a Clue token"): its
    /// name with the CR 111.4 "Token" suffix lowered, so the word appears
    /// once. A key naming no token reads as itself.
    pub fn token_noun(&self, key: &str) -> String {
        let name = self
            .token_id(key)
            .and_then(|id| self.definition(id))
            .map_or(key, |token| token.name.as_str());
        token_noun(name)
    }

    /// The raw faces `object` transforms between (CR 712.9, 712.10): a
    /// double-faced card's (including modal) or a transforming token's (CR 707.8a).
    /// Single-faced copies, melded permanents and face-down permanents have
    /// no accessible second face. Look at the physical object.
    pub fn transforming_faces(&self, object: &Object) -> Option<TransformingFaces> {
        if object.is_face_down() {
            return None;
        }
        match object.form {
            Some(_) => object.form_faces().cloned(),
            None => self.catalog_faces(object.definition_id, object.copiable_face()),
        }
    }

    /// The front-face-up faces of the catalog double-faced card `front`
    /// showing `printed`: what an object with no battlefield form, live or
    /// departed, transforms between.
    fn catalog_faces(
        &self,
        front: CardDefId,
        printed: &Arc<PrintedCharacteristics>,
    ) -> Option<TransformingFaces> {
        let (back, row) = self.back_face_row(front)?;
        Some(TransformingFaces {
            front: (front, Arc::clone(printed)),
            back: (back, Arc::clone(&row.printed)),
            back_up: false,
        })
    }

    /// The object's copiable characteristics and kind, as serialized in copy
    /// records and canonical state. A copy covering both faces hides the back.
    pub fn object_row(&self, object: &Object) -> ObjectDefinition {
        Self::object_row_with_faces(object, self.transforming_faces(object).as_ref())
    }

    fn object_row_with_faces(
        object: &Object,
        faces: Option<&TransformingFaces>,
    ) -> ObjectDefinition {
        ObjectDefinition {
            key: "",
            label: None,
            scryfall_id: None,
            printed: object.copiable_definition(),
            kind: object.kind(),
            back_face: faces
                .filter(|faces| !faces.back_up && !object.copy_overrides_faces())
                .map(|faces| faces.back.1.name.clone()),
        }
    }

    pub(crate) fn copiable_values(&self, object: &Object) -> CopiableValues {
        let faces = self.transforming_faces(object);
        CopiableValues {
            definition_id: object.definition_id.catalog_id(),
            definition: Self::object_row_with_faces(object, faces.as_ref()),
            faces,
            copy_overrides_faces: object.copy_overrides_faces(),
            copy: object.copy().cloned(),
        }
    }

    /// The catalog face that reconstructs this appearance with its inherited
    /// copy exceptions. A pending creation's exceptions apply after this match.
    pub(crate) fn catalog_copiable_row(&self, values: &CopiableValues) -> Option<CardDefId> {
        let root = values.copy.as_ref().map(|copy| copy.of);
        let back = root.and_then(|id| self.back_face_row(id).map(|(back, _)| back));
        [values.definition_id, root, back]
            .into_iter()
            .flatten()
            .find(|&id| {
                let Some(row) = self.row(id) else {
                    return false;
                };
                // A catalog back face and a single-faced copy of it both
                // lack a back_face field, but only the former has another face.
                if row.definition.back_face != values.definition.back_face
                    || (values.faces.is_none() && row.kind == DefinitionKind::BackFace)
                {
                    return false;
                }
                let mut printed = Arc::clone(&row.definition.printed);
                if let Some(copy) = &values.copy {
                    for exception in &copy.exceptions {
                        exception.apply(Arc::make_mut(&mut printed));
                    }
                }
                printed == values.definition.printed
            })
    }

    /// A departed ordinary card needs only its catalog id. Retain a snapshot
    /// when the catalog cannot reconstruct its kind, face, or copy exceptions.
    pub(crate) fn retain_copiable_values(&self, object: &Object) -> Option<Arc<CopiableValues>> {
        if object.copy().is_none()
            && object.form_faces().is_none()
            && self.definition(object.definition_id).is_some_and(|row| {
                row.kind == object.kind() && &row.printed == object.copiable_face()
            })
        {
            return None;
        }
        Some(Arc::new(self.copiable_values(object)))
    }

    /// The copiable values `lki`'s object had as it last existed (CR 608.2h).
    /// Without a retained snapshot it was an ordinary catalog appearance, so
    /// a front-face-up transforming card keeps its faces (CR 707.8a).
    pub(crate) fn departed_copiable_values(&self, lki: &ObjectLki) -> CopiableValues {
        if let Some(values) = lki.copiable.as_deref() {
            return values.clone();
        }
        let definition = self
            .definition(lki.definition_id)
            .expect("catalog copy source")
            .clone();
        CopiableValues {
            definition_id: Some(lki.definition_id),
            faces: self.catalog_faces(lki.definition_id, &definition.printed),
            definition,
            copy_overrides_faces: false,
            copy: None,
        }
    }

    /// A new card object of the card named `name`.
    pub fn instantiate(&self, name: &str, owner: PlayerId, object_id: PublicId) -> Option<Object> {
        self.instantiate_row(self.definition_id(name)?, owner, object_id)
    }

    /// A new token object of the token definition keyed `key`.
    pub fn instantiate_token(
        &self,
        key: &str,
        owner: PlayerId,
        object_id: PublicId,
    ) -> Option<Object> {
        self.instantiate_row(self.token_id(key)?, owner, object_id)
    }

    pub fn emblem_id(&self, key: &str) -> Option<CardDefId> {
        self.emblems_by_key.get(key).copied()
    }

    pub fn instantiate_emblem(&self, key: &str, owner: PlayerId, id: PublicId) -> Option<Object> {
        self.instantiate_row(self.emblem_id(key)?, owner, id)
    }

    fn instantiate_row(
        &self,
        definition_id: CardDefId,
        owner: PlayerId,
        object_id: PublicId,
    ) -> Option<Object> {
        let row = self.definition(definition_id)?;
        Some(Object::from_definition(
            object_id,
            owner,
            definition_id,
            Arc::clone(&row.printed),
            row.kind,
        ))
    }
}

/// A token's name as a singular prose noun: "Clue Token" and "Boo" read
/// "Clue token" and "Boo token"; a token named only "Token" reads "token".
pub fn token_noun(name: &str) -> String {
    match name.strip_suffix("Token") {
        Some(stem) if stem.is_empty() || stem.ends_with(' ') => format!("{stem}token"),
        _ => format!("{name} token"),
    }
}

#[cfg(test)]
mod token_noun_tests {
    use super::token_noun;

    #[test]
    fn each_token_name_says_token_once() {
        assert_eq!(token_noun("Clue Token"), "Clue token");
        assert_eq!(token_noun("Dwarf Berserker Token"), "Dwarf Berserker token");
        assert_eq!(token_noun("Token"), "token");
        assert_eq!(token_noun("Boo"), "Boo token");
        assert_eq!(token_noun("Marit Lage"), "Marit Lage token");
    }
}
